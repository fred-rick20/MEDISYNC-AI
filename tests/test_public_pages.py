import os
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from werkzeug.security import generate_password_hash

import app as medisync_app


class TestPublicPagesAndErrorHandlers(unittest.TestCase):
    def setUp(self):
        self.orig_db_path = medisync_app.DB_PATH
        self.orig_testing = medisync_app.app.config.get('TESTING')
        self.orig_debug = medisync_app.app.config.get('DEBUG')
        self.orig_propagate = medisync_app.app.config.get('PROPAGATE_EXCEPTIONS')

        self.tmp_dir = tempfile.mkdtemp(prefix='medisync_public_test_')
        medisync_app.DB_PATH = os.path.join(self.tmp_dir, 'test_users.db')
        medisync_app.init_db()
        medisync_app.app.config['TESTING'] = True
        self.client = medisync_app.app.test_client()

    def tearDown(self):
        medisync_app.DB_PATH = self.orig_db_path
        medisync_app.app.config['TESTING'] = self.orig_testing
        medisync_app.app.config['DEBUG'] = self.orig_debug
        medisync_app.app.config['PROPAGATE_EXCEPTIONS'] = self.orig_propagate
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _create_user(self, email='ada@example.com', password='Password123!'):
        conn = sqlite3.connect(medisync_app.DB_PATH)
        conn.execute(
            'INSERT INTO users (first_name, last_name, email, password) VALUES (?, ?, ?, ?)',
            ('Ada', 'Lovelace', email, generate_password_hash(password)),
        )
        conn.commit()
        conn.close()

    def test_public_routes_return_200_when_logged_out(self):
        public_routes = ['/', '/features', '/about', '/solutions', '/research', '/blog']
        for route in public_routes:
            resp = self.client.get(route, follow_redirects=False)
            self.assertEqual(resp.status_code, 200, f'Expected 200 for logged-out {route}')

        home_html = self.client.get('/').data.decode('utf-8')
        self.assertIn('Sign up', home_html)
        self.assertIn('Log in', home_html)
        self.assertNotIn('id="feedbackBtn"', home_html)
        self.assertNotIn('href="/contact"', home_html)

    def test_protected_routes_redirect_logged_out_with_next(self):
        protected_get = [
            '/ai-diagnosis',
            '/lung-cancer-prediction',
            '/breast-cancer-prediction',
            '/chat',
            '/profile',
            '/contact',
        ]
        for route in protected_get:
            resp = self.client.get(route, follow_redirects=False)
            self.assertEqual(resp.status_code, 302, f'Expected 302 for logged-out GET {route}')
            location = resp.headers.get('Location', '')
            self.assertIn('/login', location)
            self.assertIn('next=', location)

        protected_post = [
            '/predict_lung_cancer',
            '/predict_breast_cancer',
            '/api/chat',
            '/api/chat/clear',
            '/contact',
            '/feedback',
        ]
        for route in protected_post:
            resp = self.client.post(route, data={}, follow_redirects=False)
            self.assertEqual(resp.status_code, 302, f'Expected 302 for logged-out POST {route}')
            location = resp.headers.get('Location', '')
            self.assertIn('/login', location)
            self.assertIn('next=', location)

    def test_login_next_redirect_works_for_protected_page(self):
        self._create_user()
        resp = self.client.post(
            '/login?next=/profile',
            data={'email': 'ada@example.com', 'password': 'Password123!'},
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(resp.headers.get('Location', '').endswith('/profile'))

    def test_unknown_url_returns_styled_404_with_header_and_favicon(self):
        for path in ['/this-route-does-not-exist', '/assets/does-not-exist.png']:
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 404, f'Expected 404 for {path}')
            body = resp.data.decode('utf-8')
            self.assertIn('<header class="ms-header">', body)
            self.assertIn('Page not found', body)
            self.assertIn('href="/assets/favicon.svg"', body)
            self.assertIn('theme.js', body)
            self.assertNotIn('Traceback', body)

    def test_forced_error_returns_styled_500_without_traceback(self):
        medisync_app.app.config['TESTING'] = False
        medisync_app.app.config['DEBUG'] = False
        medisync_app.app.config['PROPAGATE_EXCEPTIONS'] = False

        real_render = medisync_app.render_template

        def raise_on_blog(template_name, *args, **kwargs):
            if template_name == 'blog.html':
                raise RuntimeError('internal_secret_boom_12345')
            return real_render(template_name, *args, **kwargs)

        with patch('app.render_template', side_effect=raise_on_blog):
            resp = self.client.get('/blog')

        self.assertEqual(resp.status_code, 500)
        body = resp.data.decode('utf-8')
        self.assertIn('<header class="ms-header">', body)
        self.assertIn('Something went wrong', body)
        self.assertIn('href="/assets/favicon.svg"', body)
        self.assertIn('theme.js', body)
        self.assertNotIn('Traceback', body)
        self.assertNotIn('internal_secret_boom_12345', body)


if __name__ == '__main__':
    unittest.main()
