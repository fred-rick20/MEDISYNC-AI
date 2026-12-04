import os
import shutil
import sqlite3
import tempfile
import unittest

import app as medisync_app


class TestSignupRules(unittest.TestCase):
    def setUp(self):
        self.orig_db_path = medisync_app.DB_PATH
        self.tmp_dir = tempfile.mkdtemp(prefix='medisync_signup_test_')
        medisync_app.DB_PATH = os.path.join(self.tmp_dir, 'test_users.db')
        medisync_app.init_db()
        medisync_app.app.config['TESTING'] = True
        self.client = medisync_app.app.test_client()

    def tearDown(self):
        medisync_app.DB_PATH = self.orig_db_path
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _post_signup(self, first_name='Ada', last_name='Lovelace', email='ada@example.com',
                     password='Password1', confirm_password=None, follow_redirects=False):
        if confirm_password is None:
            confirm_password = password
        return self.client.post(
            '/signup',
            data={
                'first_name': first_name,
                'last_name': last_name,
                'email': email,
                'password': password,
                'confirm_password': confirm_password,
            },
            follow_redirects=follow_redirects,
        )

    def _user_count(self):
        conn = sqlite3.connect(medisync_app.DB_PATH)
        count = conn.execute('SELECT COUNT(*) FROM users').fetchone()[0]
        conn.close()
        return count

    def test_seven_char_password_rejected(self):
        resp = self._post_signup(password='1234567')
        self.assertEqual(resp.status_code, 200)
        body = resp.data.decode('utf-8')
        self.assertIn('Password must be at least 8 characters.', body)
        self.assertIn('value="Ada"', body)
        self.assertIn('value="Lovelace"', body)
        self.assertIn('value="ada@example.com"', body)
        self.assertNotIn('value="1234567"', body)
        self.assertEqual(self._user_count(), 0)

    def test_eight_char_password_accepted_and_redirects_to_login_with_flash(self):
        resp = self._post_signup(password='12345678', follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(resp.headers.get('Location', '').endswith('/login'))

        set_cookies = resp.headers.getlist('Set-Cookie')
        self.assertTrue(
            any('SameSite=Lax' in cookie for cookie in set_cookies),
            f'Expected SameSite=Lax in Set-Cookie headers, got: {set_cookies}',
        )

        follow = self.client.get('/login')
        self.assertEqual(follow.status_code, 200)
        self.assertIn('Account created. Please log in.', follow.data.decode('utf-8'))
        self.assertEqual(self._user_count(), 1)

        # Refreshing /login should not re-display the consumed flash message
        refresh = self.client.get('/login')
        self.assertNotIn('Account created. Please log in.', refresh.data.decode('utf-8'))

        # Verify login works and session cookie includes SameSite=Lax
        login_resp = self.client.post(
            '/login',
            data={'email': 'ada@example.com', 'password': '12345678'},
            follow_redirects=False,
        )
        self.assertEqual(login_resp.status_code, 302)
        login_cookies = login_resp.headers.getlist('Set-Cookie')
        self.assertTrue(
            any('SameSite=Lax' in cookie for cookie in login_cookies),
            f'Expected SameSite=Lax on login Set-Cookie, got: {login_cookies}',
        )

    def test_129_char_password_rejected(self):
        resp = self._post_signup(password='a' * 129)
        self.assertEqual(resp.status_code, 200)
        self.assertIn('Password must be 128 characters or fewer.', resp.data.decode('utf-8'))
        self.assertEqual(self._user_count(), 0)

    def test_duplicate_email_rejected(self):
        first = self._post_signup(password='validpass', follow_redirects=False)
        self.assertEqual(first.status_code, 302)

        dup = self._post_signup(first_name='Grace', last_name='Hopper', email='ada@example.com', password='validpass')
        self.assertEqual(dup.status_code, 200)
        body = dup.data.decode('utf-8')
        self.assertIn('Email already exists', body)
        self.assertIn('value="Grace"', body)
        self.assertIn('value="ada@example.com"', body)
        self.assertEqual(self._user_count(), 1)

    def test_password_mismatch_rejected(self):
        resp = self._post_signup(password='validpass1', confirm_password='validpass2')
        self.assertEqual(resp.status_code, 200)
        body = resp.data.decode('utf-8')
        self.assertIn('Passwords do not match', body)
        self.assertIn('value="Ada"', body)
        self.assertEqual(self._user_count(), 0)


if __name__ == '__main__':
    unittest.main()
