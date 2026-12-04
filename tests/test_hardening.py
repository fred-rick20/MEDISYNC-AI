import io
import os
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from werkzeug.security import generate_password_hash

import app as medisync_app


class FakeClock:
    def __init__(self, start=1000.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TestHardening(unittest.TestCase):
    def setUp(self):
        self.orig_db_path = medisync_app.DB_PATH
        self.orig_clock = medisync_app._login_clock
        self.orig_testing = medisync_app.app.config.get('TESTING')
        self.orig_debug = medisync_app.app.config.get('DEBUG')
        self.orig_propagate = medisync_app.app.config.get('PROPAGATE_EXCEPTIONS')

        medisync_app._login_attempts.clear()
        self.clock = FakeClock()
        medisync_app._login_clock = self.clock

        self.tmp_dir = tempfile.mkdtemp(prefix='medisync_hardening_test_')
        medisync_app.DB_PATH = os.path.join(self.tmp_dir, 'test_users.db')
        medisync_app.init_db()
        medisync_app.app.config['TESTING'] = True
        self.client = medisync_app.app.test_client()

        conn = sqlite3.connect(medisync_app.DB_PATH)
        conn.execute(
            'INSERT INTO users (first_name, last_name, email, password) VALUES (?, ?, ?, ?)',
            ('Ada', 'Lovelace', 'ada@example.com', generate_password_hash('Password123!')),
        )
        conn.commit()
        conn.close()

    def tearDown(self):
        medisync_app.DB_PATH = self.orig_db_path
        medisync_app._login_clock = self.orig_clock
        medisync_app._login_attempts.clear()
        medisync_app.app.config['TESTING'] = self.orig_testing
        medisync_app.app.config['DEBUG'] = self.orig_debug
        medisync_app.app.config['PROPAGATE_EXCEPTIONS'] = self.orig_propagate
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_sixth_failed_login_returns_429_and_recovers_after_window(self):
        for _ in range(5):
            resp = self.client.post(
                '/login',
                data={'email': 'ada@example.com', 'password': 'wrongpassword'},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn('Invalid email or password', resp.data.decode('utf-8'))

        # 6th attempt within 15 minutes returns HTTP 429
        locked = self.client.post(
            '/login',
            data={'email': 'ADA@example.com', 'password': 'Password123!'},
        )
        self.assertEqual(locked.status_code, 429)
        self.assertIn(
            'Too many failed attempts. Please wait a few minutes and try again.',
            locked.data.decode('utf-8'),
        )

        # Advance clock past 15-minute window: valid login succeeds
        self.clock.advance(medisync_app.LOGIN_RATE_LIMIT_WINDOW_SECONDS + 1)
        ok = self.client.post(
            '/login',
            data={'email': 'ada@example.com', 'password': 'Password123!'},
            follow_redirects=False,
        )
        self.assertEqual(ok.status_code, 302)

    def test_successful_login_clears_failed_counter(self):
        for _ in range(4):
            resp = self.client.post(
                '/login',
                data={'email': 'ada@example.com', 'password': 'wrongpassword'},
            )
            self.assertEqual(resp.status_code, 200)

        # Successful login resets counter
        ok = self.client.post(
            '/login',
            data={'email': 'ada@example.com', 'password': 'Password123!'},
            follow_redirects=False,
        )
        self.assertEqual(ok.status_code, 302)
        self.client.get('/logout')

        # 5 more failed attempts are allowed before the 6th is rate-limited
        for _ in range(5):
            resp = self.client.post(
                '/login',
                data={'email': 'ada@example.com', 'password': 'wrongpassword'},
            )
            self.assertEqual(resp.status_code, 200)

        sixth = self.client.post(
            '/login',
            data={'email': 'ada@example.com', 'password': 'wrongpassword'},
        )
        self.assertEqual(sixth.status_code, 429)

    def test_security_headers_present_on_responses(self):
        resp = self.client.get('/')
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get('X-Content-Type-Options'), 'nosniff')
        self.assertEqual(resp.headers.get('X-Frame-Options'), 'DENY')
        self.assertEqual(resp.headers.get('Referrer-Policy'), 'strict-origin-when-cross-origin')
        self.assertNotIn('Content-Security-Policy', resp.headers)

    def test_debug_off_by_default_and_on_when_flask_debug_set(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('FLASK_DEBUG', None)
            self.assertFalse(medisync_app._is_debug_enabled())

        with patch.dict(os.environ, {'FLASK_DEBUG': '1'}, clear=False):
            self.assertTrue(medisync_app._is_debug_enabled())

        with patch.dict(os.environ, {'FLASK_DEBUG': 'true'}, clear=False):
            self.assertTrue(medisync_app._is_debug_enabled())

        with patch.dict(os.environ, {'FLASK_DEBUG': '0'}, clear=False):
            self.assertFalse(medisync_app._is_debug_enabled())

    def test_secret_key_reads_env_or_warns_without_printing_key(self):
        with patch.dict(os.environ, {'SECRET_KEY': 'test-ephemeral-secret'}, clear=False):
            self.assertEqual(medisync_app._load_secret_key(), 'test-ephemeral-secret')

        buf = io.StringIO()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('SECRET_KEY', None)
            with redirect_stdout(buf):
                generated = medisync_app._load_secret_key()
        self.assertTrue(len(generated) >= 32)
        warning_out = buf.getvalue()
        self.assertIn('SECRET_KEY', warning_out)
        self.assertNotIn(generated, warning_out)


if __name__ == '__main__':
    unittest.main()
