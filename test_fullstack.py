"""
End-to-End Automated Integration Test Suite
Validates Scikit-Learn Models, Flask REST APIs, Database Persistence, and Auth
"""

import sys
import json
import unittest
import numpy as np

# Fix Windows console UTF-8 output if needed
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from app import app, calculate_student_evaluation, ML_MODELS, ML_METADATA
from database import db_session, PredictionRecord, User

class TestStudentFullStackSystem(unittest.TestCase):

    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True

    def test_01_ml_models_loaded(self):
        """Verify Scikit-Learn models and metadata are present"""
        print("\n[TEST] 1. Checking Scikit-Learn Models...")
        self.assertIn('random_forest', ML_MODELS)
        self.assertIn('gradient_boosting', ML_MODELS)
        self.assertIn('polynomial_ridge', ML_MODELS)
        self.assertIn('classifier', ML_MODELS)
        print(f" Loaded ML Models: {list(ML_MODELS.keys())}")

    def test_02_predict_inference_accuracy(self):
        """Test prediction output across different student profiles"""
        print("[TEST] 2. Testing ML Inference & Scoring Engine...")
        
        # Profile A: Top Achiever (High study, high attendance, low stress)
        top_data = {
            'study_hours': 34,
            'attendance': 96,
            'previous_score': 92,
            'assignment_completion': 95,
            'discipline_rating': 9,
            'sleep_hours': 7.8,
            'tutoring_sessions': 3,
            'stress_level': 2,
            'parent_education': 2,
            'extracurricular': 1
        }
        res_top = calculate_student_evaluation(top_data, model_override='gradient_boosting')
        self.assertGreaterEqual(res_top['expected_marks'], 80.0)
        self.assertEqual(res_top['pass_status'], 'PASS')
        self.assertIn(res_top['performance_category'], ['Excellent', 'Good'])
        print(f" Top Student: Score = {res_top['expected_marks']}, Grade = {res_top['grade']}, Category = {res_top['performance_category']}")

        # Profile B: At Risk Student (Low study, low attendance, high stress)
        risk_data = {
            'study_hours': 4,
            'attendance': 50,
            'previous_score': 45,
            'assignment_completion': 40,
            'discipline_rating': 3,
            'sleep_hours': 4.5,
            'tutoring_sessions': 0,
            'stress_level': 9,
            'parent_education': 0,
            'extracurricular': 0
        }
        res_risk = calculate_student_evaluation(risk_data, model_override='random_forest')
        self.assertLess(res_risk['expected_marks'], 60.0)
        print(f" At-Risk Student: Score = {res_risk['expected_marks']}, Grade = {res_risk['grade']}, Category = {res_risk['performance_category']}")

    def test_03_explainability_attributions(self):
        """Test feature attribution and explainability breakdown"""
        print("[TEST] 3. Testing Local Explainability & Feature Attribution...")
        sample_data = {
            'study_hours': 35,
            'attendance': 60,
            'previous_score': 75,
            'assignment_completion': 80,
            'discipline_rating': 7,
            'sleep_hours': 5.0,
            'tutoring_sessions': 2,
            'stress_level': 8,
            'parent_education': 1,
            'extracurricular': 1
        }
        res = calculate_student_evaluation(sample_data)
        attributions = res.get('feature_attributions', [])
        self.assertGreater(len(attributions), 0)
        
        # Study should be strongly positive
        study_attr = next((a for a in attributions if a['feature'] == 'study_hours'), None)
        self.assertIsNotNone(study_attr)
        self.assertGreater(study_attr['impact_score'], 0)

        # Stress should be negative
        stress_attr = next((a for a in attributions if a['feature'] == 'stress_level'), None)
        self.assertIsNotNone(stress_attr)
        self.assertLess(stress_attr['impact_score'], 0)
        print(f" Feature attributions computed: {len(attributions)} factors analyzed.")

    def test_04_api_endpoints(self):
        """Test REST API endpoints"""
        print("[TEST] 4. Testing Flask REST API Endpoints...")
        
        # Health
        res_health = self.app.get('/api/health')
        self.assertEqual(res_health.status_code, 200)

        # Model Info & ML Models list
        res_models = self.app.get('/api/ml/models')
        self.assertEqual(res_models.status_code, 200)
        models_data = json.loads(res_models.data)
        self.assertTrue(models_data['success'])
        self.assertGreaterEqual(len(models_data['models']), 3)

        # Single Prediction API
        pred_payload = {
            'study_hours': 22,
            'attendance': 88,
            'previous_score': 78,
            'assignment_completion': 85,
            'discipline_rating': 8,
            'sleep_hours': 7.5,
            'tutoring_sessions': 2,
            'stress_level': 3,
            'parent_education': 1,
            'extracurricular': 1
        }
        res_pred = self.app.post('/api/predict', json=pred_payload)
        self.assertEqual(res_pred.status_code, 200)
        pred_json = json.loads(res_pred.data)
        self.assertTrue(pred_json['success'])
        self.assertIn('expected_marks', pred_json)
        self.assertIn('grade', pred_json)

        # History API
        res_history = self.app.get('/api/history')
        self.assertEqual(res_history.status_code, 200)
        hist_json = json.loads(res_history.data)
        self.assertGreaterEqual(hist_json['count'], 1)

        # Batch Prediction API
        batch_payload = {
            'records': [
                {'study_hours': 30, 'attendance': 90, 'previous_score': 85},
                {'study_hours': 10, 'attendance': 60, 'previous_score': 55}
            ]
        }
        res_batch = self.app.post('/api/predict-batch', json=batch_payload)
        self.assertEqual(res_batch.status_code, 200)
        batch_json = json.loads(res_batch.data)
        self.assertEqual(batch_json['total_students'], 2)
        print(" All API endpoints (/api/health, /api/ml/models, /api/predict, /api/history, /api/predict-batch) passed!")

if __name__ == '__main__':
    unittest.main(verbosity=2)
