import os
import shutil
import sqlite3
import tempfile
import unittest
from werkzeug.security import generate_password_hash

import app as medisync_app


class TestCleanup(unittest.TestCase):
    def setUp(self):
        self.orig_db_path = medisync_app.DB_PATH
        self.tmp_dir = tempfile.mkdtemp(prefix='medisync_cleanup_test_')
        medisync_app.DB_PATH = os.path.join(self.tmp_dir, 'test_users.db')
        medisync_app.init_db()
        medisync_app.app.config['TESTING'] = True
        self.client = medisync_app.app.test_client()

    def tearDown(self):
        medisync_app.DB_PATH = self.orig_db_path
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _login_user(self):
        conn = sqlite3.connect(medisync_app.DB_PATH)
        conn.execute(
            'INSERT INTO users (first_name, last_name, email, password) VALUES (?, ?, ?, ?)',
            ('Ada', 'Lovelace', 'ada@example.com', generate_password_hash('Password123!')),
        )
        conn.commit()
        conn.close()
        resp = self.client.post('/login', data={'email': 'ada@example.com', 'password': 'Password123!'})
        self.assertEqual(resp.status_code, 302)

    def test_logged_in_settings_returns_styled_404(self):
        self._login_user()
        resp = self.client.get('/settings')
        self.assertEqual(resp.status_code, 404)
        body = resp.data.decode('utf-8')
        self.assertIn('<header class="ms-header">', body)
        self.assertIn('Page not found', body)

    def test_no_hardcoded_accuracy_fields_in_algorithm_dicts(self):
        for mapping in (
            medisync_app.ALGORITHMS,
            medisync_app.LUNG_CANCER_ALGORITHMS,
            medisync_app.BREAST_CANCER_ALGORITHMS,
        ):
            for key, info in mapping.items():
                self.assertNotIn('accuracy', info, f'Unexpected accuracy key in {key}')
                self.assertNotIn('%', str(info.get('name', '')), f'Unexpected % in {key} name')

    def test_footer_chat_link_hidden_when_logged_out_and_shown_when_logged_in(self):
        logged_out_html = self.client.get('/').data.decode('utf-8')
        footer_out = logged_out_html.split('<footer', 1)[1]
        self.assertNotIn('href="/chat"', footer_out)

        self._login_user()
        logged_in_html = self.client.get('/').data.decode('utf-8')
        footer_in = logged_in_html.split('<footer', 1)[1]
        self.assertIn('href="/chat"', footer_in)


if __name__ == '__main__':
    unittest.main()
