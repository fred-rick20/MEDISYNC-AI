import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import app as app_mod


SYMPTOM_FIELDS = [
    'smoking',
    'yellow_fingers',
    'anxiety',
    'peer_pressure',
    'chronic_disease',
    'fatigue',
    'allergy',
    'wheezing',
    'alcohol',
    'coughing',
    'shortness_of_breath',
    'swallowing_difficulty',
    'chest_pain',
]


class TestLungGenderEncoding(unittest.TestCase):
    def setUp(self):
        self.orig_db_path = app_mod.DB_PATH
        self.tmp_dir = tempfile.mkdtemp(prefix='medisync_gender_test_')
        app_mod.DB_PATH = os.path.join(self.tmp_dir, 'test_users.db')
        app_mod.init_db()

        self.client = app_mod.app.test_client()
        self.client.post('/signup', data={
            'first_name': 'Test',
            'last_name': 'User',
            'email': 'gender@example.test',
            'password': 'TestPassword123!',
            'confirm_password': 'TestPassword123!',
        })
        self.client.post('/login', data={
            'email': 'gender@example.test',
            'password': 'TestPassword123!',
        })

    def tearDown(self):
        app_mod.DB_PATH = self.orig_db_path
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _build_payload(self, gender, age='45', symptom_val='1'):
        payload = {
            'gender': str(gender),
            'age': str(age),
            'algorithm': 'logistic',
        }
        for field in SYMPTOM_FIELDS:
            payload[field] = str(symptom_val)
        return payload

    def test_male_form_value_1_maps_to_1(self):
        captured = {}

        def fake_predict(features):
            captured['features'] = list(features)
            return 0, 0.05

        with patch.object(app_mod, 'predict_lung_cancer', side_effect=fake_predict):
            resp = self.client.post('/predict_lung_cancer', data=self._build_payload(gender='1'))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(captured['features']), 15)
        self.assertEqual(captured['features'][0], 1)
        self.assertEqual(captured['features'][1], 45)
        self.assertEqual(captured['features'][2:], [0] * 13)

    def test_female_form_value_2_maps_to_0(self):
        captured = {}

        def fake_predict(features):
            captured['features'] = list(features)
            return 0, 0.05

        with patch.object(app_mod, 'predict_lung_cancer', side_effect=fake_predict):
            resp = self.client.post('/predict_lung_cancer', data=self._build_payload(gender='2', symptom_val='2'))

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(captured['features']), 15)
        self.assertEqual(captured['features'][0], 0)
        self.assertEqual(captured['features'][1], 45)
        self.assertEqual(captured['features'][2:], [1] * 13)


if __name__ == '__main__':
    unittest.main()
