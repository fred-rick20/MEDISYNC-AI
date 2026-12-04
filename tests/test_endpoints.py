import os
import shutil
import sqlite3
import tempfile
import unittest
from werkzeug.security import generate_password_hash

import app as medisync_app


class TestEndpoints(unittest.TestCase):
    def setUp(self):
        self.orig_db_path = medisync_app.DB_PATH
        self.tmp_dir = tempfile.mkdtemp(prefix='medisync_endpoints_test_')
        medisync_app.DB_PATH = os.path.join(self.tmp_dir, 'test_users.db')
        medisync_app.init_db()
        medisync_app.app.config['TESTING'] = True
        self.client = medisync_app.app.test_client()

    def tearDown(self):
        medisync_app.DB_PATH = self.orig_db_path
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _create_user(self, first_name, last_name, email, password='Password123!'):
        conn = sqlite3.connect(medisync_app.DB_PATH)
        cur = conn.cursor()
        cur.execute(
            'INSERT INTO users (first_name, last_name, email, password) VALUES (?, ?, ?, ?)',
            (first_name, last_name, email, generate_password_hash(password)),
        )
        user_id = cur.lastrowid
        conn.commit()
        conn.close()
        return user_id

    def _login(self, email, password='Password123!'):
        resp = self.client.post(
            '/login',
            data={'email': email, 'password': password},
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 302)

    def test_logged_out_requests_refused(self):
        for endpoint, payload in [
            ('/contact', {'name': 'A', 'email': 'a@example.com', 'subject': 'Hi', 'message': 'Hello'}),
            ('/feedback', {'feedback': 'Great app'}),
            ('/api/chat/clear', {}),
        ]:
            resp = self.client.post(endpoint, data=payload, follow_redirects=False)
            self.assertEqual(resp.status_code, 302, f'{endpoint} should redirect when logged out')
            self.assertIn('/login', resp.headers.get('Location', ''))

    def test_contact_valid_submission_persists_trimmed_values(self):
        user_id = self._create_user('Alice', 'Tester', 'alice@example.com')
        self._login('alice@example.com')

        resp = self.client.post(
            '/contact',
            data={
                'name': '  Alice Tester  ',
                'email': '  alice@example.com  ',
                'subject': '  Question  ',
                'message': '  Hello from tests.  ',
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body['ok'])

        conn = sqlite3.connect(medisync_app.DB_PATH)
        rows = conn.execute(
            'SELECT user_id, name, email, subject, message FROM contact_messages'
        ).fetchall()
        conn.close()
        self.assertEqual(
            rows,
            [(user_id, 'Alice Tester', 'alice@example.com', 'Question', 'Hello from tests.')],
        )

    def test_contact_invalid_submissions_rejected_with_field_name(self):
        self._create_user('Alice', 'Tester', 'alice@example.com')
        self._login('alice@example.com')

        # Missing field
        r_missing = self.client.post(
            '/contact',
            data={'name': 'Alice', 'email': 'alice@example.com', 'subject': '   ', 'message': 'Hello'},
        )
        self.assertEqual(r_missing.status_code, 400)
        self.assertEqual(r_missing.get_json()['field'], 'subject')

        # Too long
        r_long = self.client.post(
            '/contact',
            data={'name': 'A' * 101, 'email': 'alice@example.com', 'subject': 'Hi', 'message': 'Hello'},
        )
        self.assertEqual(r_long.status_code, 400)
        self.assertEqual(r_long.get_json()['field'], 'name')

        r_msg_long = self.client.post(
            '/contact',
            data={'name': 'Alice', 'email': 'alice@example.com', 'subject': 'Hi', 'message': 'M' * 2001},
        )
        self.assertEqual(r_msg_long.status_code, 400)
        self.assertEqual(r_msg_long.get_json()['field'], 'message')

        # Bad email
        r_email = self.client.post(
            '/contact',
            data={'name': 'Alice', 'email': 'not-an-email', 'subject': 'Hi', 'message': 'Hello'},
        )
        self.assertEqual(r_email.status_code, 400)
        self.assertEqual(r_email.get_json()['field'], 'email')

        conn = sqlite3.connect(medisync_app.DB_PATH)
        count = conn.execute('SELECT COUNT(*) FROM contact_messages').fetchone()[0]
        conn.close()
        self.assertEqual(count, 0)

    def test_feedback_valid_and_empty_submissions(self):
        user_id = self._create_user('Bob', 'Tester', 'bob@example.com')
        self._login('bob@example.com')

        # Empty feedback rejected
        r_empty = self.client.post('/feedback', json={'feedback': '   '})
        self.assertEqual(r_empty.status_code, 400)
        self.assertEqual(r_empty.get_json()['field'], 'feedback')

        # Too long feedback rejected
        r_long = self.client.post('/feedback', json={'feedback': 'F' * 2001})
        self.assertEqual(r_long.status_code, 400)
        self.assertEqual(r_long.get_json()['field'], 'feedback')

        # Valid feedback stored
        r_ok = self.client.post('/feedback', json={'feedback': '  Clear layout!  '})
        self.assertEqual(r_ok.status_code, 200)
        self.assertTrue(r_ok.get_json()['ok'])

        conn = sqlite3.connect(medisync_app.DB_PATH)
        rows = conn.execute('SELECT user_id, message FROM feedback').fetchall()
        conn.close()
        self.assertEqual(rows, [(user_id, 'Clear layout!')])

    def test_chat_clear_deletes_only_current_users_rows(self):
        user1_id = self._create_user('User', 'One', 'user1@example.com')
        user2_id = self._create_user('User', 'Two', 'user2@example.com')

        conn = sqlite3.connect(medisync_app.DB_PATH)
        conn.execute(
            'INSERT INTO chat_history (user_id, sender, message) VALUES (?, ?, ?)',
            (user1_id, 'user', 'User 1 question'),
        )
        conn.execute(
            'INSERT INTO chat_history (user_id, sender, message) VALUES (?, ?, ?)',
            (user1_id, 'assistant', 'User 1 reply'),
        )
        conn.execute(
            'INSERT INTO chat_history (user_id, sender, message) VALUES (?, ?, ?)',
            (user2_id, 'user', 'User 2 question'),
        )
        conn.commit()
        conn.close()

        self._login('user1@example.com')
        resp = self.client.post('/api/chat/clear', json={})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.get_json()['ok'])

        conn = sqlite3.connect(medisync_app.DB_PATH)
        u1_rows = conn.execute('SELECT message FROM chat_history WHERE user_id = ?', (user1_id,)).fetchall()
        u2_rows = conn.execute('SELECT message FROM chat_history WHERE user_id = ?', (user2_id,)).fetchall()
        conn.close()
        self.assertEqual(u1_rows, [])
        self.assertEqual(u2_rows, [('User 2 question',)])


if __name__ == '__main__':
    unittest.main()
