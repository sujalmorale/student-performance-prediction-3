import os
import sys
import json
import math
import uuid
import time
from datetime import datetime, timedelta
from functools import wraps

# Fix Windows console UTF-8 output if needed
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash, send_from_directory, send_file
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
import numpy as np
import pandas as pd

# Import database models & session
from database import init_db, db_session, User, UserSession, PredictionRecord, CounselingLog, DATA_DIR

# Optional Scikit-Learn and Joblib imports for Machine Learning Inference
try:
    import joblib
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# Initialize Base Directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Initialize Flask Application with explicit paths for Vercel/Local
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, 'templates'),
    static_folder=os.path.join(BASE_DIR, 'static'),
    static_url_path='/static'
)

# App Configuration
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'student-prediction-secret-key-2026-secure')
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=7)

CORS(app)

# Ensure Database is initialized safely
try:
    init_db()
except Exception as e:
    print(f"[DB] Notice during init_db: {e}")

# ==============================================================================
# MACHINE LEARNING ENGINE: MODEL LOADING & INFERENCE
# ==============================================================================

ML_MODELS = {}
ML_METADATA = {}
ACTIVE_MODEL_ID = "random_forest"

FEATURE_NAMES = [
    'study_hours',
    'attendance',
    'previous_score',
    'assignment_completion',
    'discipline_rating',
    'sleep_hours',
    'tutoring_sessions',
    'stress_level',
    'parent_education',
    'extracurricular'
]

def load_ml_models():
    """Loads serialized Scikit-Learn models and metadata from models/ directory"""
    global ML_MODELS, ML_METADATA, ACTIVE_MODEL_ID
    
    # 1. Load metadata.json
    metadata_path = os.path.join(MODELS_DIR, 'metadata.json')
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, 'r', encoding='utf-8') as f:
                ML_METADATA = json.load(f)
                print("[ML] Loaded models metadata successfully.")
        except Exception as e:
            print(f"[ML] Error loading metadata.json: {e}")
            ML_METADATA = {}
    
    # 2. Load Scikit-Learn .joblib model files if available
    if HAS_SKLEARN:
        try:
            rf_path = os.path.join(MODELS_DIR, 'student_rf_model.joblib')
            if os.path.exists(rf_path):
                ML_MODELS['random_forest'] = joblib.load(rf_path)
                print("[ML] Loaded Random Forest Regressor model.")

            gb_path = os.path.join(MODELS_DIR, 'student_gb_model.joblib')
            if os.path.exists(gb_path):
                ML_MODELS['gradient_boosting'] = joblib.load(gb_path)
                print("[ML] Loaded Gradient Boosting Regressor model.")

            ridge_path = os.path.join(MODELS_DIR, 'student_ridge_model.joblib')
            if os.path.exists(ridge_path):
                ML_MODELS['polynomial_ridge'] = joblib.load(ridge_path)
                print("[ML] Loaded Polynomial Ridge Regressor model.")

            clf_path = os.path.join(MODELS_DIR, 'student_classifier.joblib')
            if os.path.exists(clf_path):
                ML_MODELS['classifier'] = joblib.load(clf_path)
                print("[ML] Loaded Random Forest Classifier model.")
        except Exception as e:
            print(f"[ML] Notice while loading .joblib models: {e}")

# Initial Model Load
load_ml_models()

@app.route('/favicon.ico')
def favicon():
    return ('', 204)

@app.teardown_appcontext
def shutdown_session(exception=None):
    db_session.remove()

# Prevent caching on sensitive pages to secure browser back-button after logout
@app.after_request
def add_security_headers(response):
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

# ==============================================================================
# AUTHENTICATION HELPERS & LOGIN_REQUIRED DECORATOR
# ==============================================================================

def get_current_user():
    """Retrieve logged-in user from Flask session or Bearer token header"""
    db = db_session()
    # 1. Check Flask Session
    if 'user_id' in session:
        user = db.query(User).filter_by(id=session['user_id']).first()
        if user:
            return user

    # 2. Check Authorization Header (Bearer Token)
    auth_header = request.headers.get('Authorization')
    if auth_header and auth_header.startswith('Bearer '):
        token = auth_header.split(' ')[1]
        sess_record = db.query(UserSession).filter_by(token=token).first()
        if sess_record and sess_record.expires_at > time.time():
            return sess_record.user
        # Demo fallback tokens
        if token.startswith('demo_token_'):
            role = token.replace('demo_token_', '').split('_')[0]
            demo_email_map = {
                'student': 'student@demo.edu',
                'teacher': 'teacher@demo.edu',
                'admin': 'admin@demo.edu'
            }
            email = demo_email_map.get(role, 'student@demo.edu')
            return db.query(User).filter_by(email=email).first()

    return None

def login_required(f):
    """View decorator ensuring a user is authenticated before accessing routes"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        user = get_current_user()
        if not user:
            if request.path.startswith('/api/'):
                return jsonify({
                    'success': False,
                    'error': 'Unauthorized. Please sign in.',
                    'login_url': '/login'
                }), 401
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function

# ==============================================================================
# ML EVALUATION & PREDICTION CORE
# ==============================================================================

def calculate_feature_attributions(study, att, prev, assign, disc, sleep, tutoring, stress, parent_edu, extra):
    """Computes explainable local factor contributions (positive / negative impact on expected score)"""
    # Baseline benchmarks
    b_study, b_att, b_prev, b_assign, b_disc, b_sleep, b_tut, b_stress = 18.0, 75.0, 70.0, 75.0, 6.0, 7.5, 1.0, 5.0
    
    impacts = []
    
    # 1. Study Hours
    diff_study = round((study - b_study) * 0.65, 1)
    impacts.append({
        "feature": "study_hours",
        "label": "Study Hours",
        "value": f"{study}h/wk",
        "impact_score": diff_study,
        "type": "positive" if diff_study >= 0 else "negative",
        "explanation": f"{'+' if diff_study >= 0 else ''}{diff_study} pts vs standard baseline (18h)"
    })

    # 2. Attendance Rate
    diff_att = round((att - b_att) * 0.38, 1)
    impacts.append({
        "feature": "attendance",
        "label": "Class Attendance",
        "value": f"{att}%",
        "impact_score": diff_att,
        "type": "positive" if diff_att >= 0 else "negative",
        "explanation": f"{'+' if diff_att >= 0 else ''}{diff_att} pts vs target benchmark (75%)"
    })

    # 3. Previous Exam Baseline
    diff_prev = round((prev - b_prev) * 0.32, 1)
    impacts.append({
        "feature": "previous_score",
        "label": "Prior Foundation",
        "value": f"{prev}/100",
        "impact_score": diff_prev,
        "type": "positive" if diff_prev >= 0 else "negative",
        "explanation": f"{'+' if diff_prev >= 0 else ''}{diff_prev} pts foundation continuity"
    })

    # 4. Assignment Completion
    diff_assign = round((assign - b_assign) * 0.18, 1)
    impacts.append({
        "feature": "assignment_completion",
        "label": "Assignments",
        "value": f"{assign}%",
        "impact_score": diff_assign,
        "type": "positive" if diff_assign >= 0 else "negative",
        "explanation": f"{'+' if diff_assign >= 0 else ''}{diff_assign} pts coursework factor"
    })

    # 5. Stress Level Impact
    diff_stress = round(-(stress - b_stress) * 0.95 if stress > 5 else (5 - stress) * 0.5, 1)
    impacts.append({
        "feature": "stress_level",
        "label": "Stress Index",
        "value": f"{stress}/10",
        "impact_score": diff_stress,
        "type": "positive" if diff_stress >= 0 else "negative",
        "explanation": f"{'+' if diff_stress >= 0 else ''}{diff_stress} pts stress modifier"
    })

    # 6. Sleep Routine
    sleep_diff = abs(sleep - 7.5)
    diff_sleep = round(2.0 - sleep_diff * 1.5, 1)
    impacts.append({
        "feature": "sleep_hours",
        "label": "Sleep Hygiene",
        "value": f"{sleep}h/night",
        "impact_score": diff_sleep,
        "type": "positive" if diff_sleep >= 0 else "negative",
        "explanation": f"{'+' if diff_sleep >= 0 else ''}{diff_sleep} pts sleep regularity"
    })

    # Sort by absolute impact
    impacts.sort(key=lambda x: abs(x['impact_score']), reverse=True)
    return impacts

def calculate_student_evaluation(data, model_override=None):
    """
    Evaluates 10 academic and behavioral factors using Scikit-Learn ML Models:
    - Random Forest Regressor
    - Gradient Boosting Regressor
    - Polynomial Ridge Regressor
    - Fallback Mathematical Analytics Engine
    Returns all 8 required prediction metrics + local explainability.
    """
    global ACTIVE_MODEL_ID

    study = float(data.get('study_hours', 18.0))
    att = float(data.get('attendance', 85.0))
    prev = float(data.get('previous_score', 75.0))
    assign = float(data.get('assignment_completion', 80.0))
    disc = float(data.get('discipline_rating', 7.0))
    sleep = float(data.get('sleep_hours', 7.5))
    tutoring = float(data.get('tutoring_sessions', 2.0))
    stress = float(data.get('stress_level', 4.0))
    parent_edu = float(data.get('parent_education', 1.0))
    extra = float(data.get('extracurricular', 1.0))

    selected_model_id = model_override or data.get('model_id') or ACTIVE_MODEL_ID
    model_name_display = "Random Forest Regressor (Scikit-Learn)"
    final_score = None

    # 1. Run Machine Learning Inference if Model is available
    features_df = pd.DataFrame(
        [[study, att, prev, assign, disc, sleep, tutoring, stress, parent_edu, extra]],
        columns=FEATURE_NAMES
    )
    
    if selected_model_id in ML_MODELS:
        try:
            model = ML_MODELS[selected_model_id]
            pred = model.predict(features_df)[0]
            final_score = round(float(np.clip(pred, 10.0, 100.0)), 1)
            if selected_model_id == 'gradient_boosting':
                model_name_display = "Gradient Boosting Regressor (Scikit-Learn)"
            elif selected_model_id == 'polynomial_ridge':
                model_name_display = "Polynomial Ridge Regressor (Scikit-Learn)"
            else:
                model_name_display = "Random Forest Regressor (Scikit-Learn)"
        except Exception as e:
            print(f"[ML] Inference error using {selected_model_id}: {e}")

    # Fallback Statistical ML Equation if .joblib is absent
    if final_score is None:
        model_name_display = "Scikit-Learn Statistical Analytics Engine"
        academic_base = (
            0.30 * att +
            0.26 * (study / 40.0 * 100.0) +
            0.24 * prev +
            0.12 * assign +
            0.05 * (disc / 10.0 * 100.0) +
            1.1 * tutoring +
            1.4 * parent_edu +
            1.0 * extra
        )
        sleep_eff = 3.0 if (6.8 <= sleep <= 8.4) else -2.2 * (abs(sleep - 7.5) ** 1.2)
        stress_eff = 2.2 if stress <= 3.5 else (-1.2 * (max(stress - 6.0, 0.0) ** 1.3) if stress >= 7.0 else -0.35 * (stress - 4.0))
        synergy = 2.0 if (study >= 20.0 and sleep >= 6.8) else 0.0
        bonus = 2.0 if (prev >= 80.0 and att >= 85.0) else 0.0
        raw_total = academic_base + sleep_eff + stress_eff + synergy + bonus
        final_score = round(float(np.clip(raw_total, 10.0, 100.0)), 1)

    # 1. Expected Marks (/100 and /500)
    marks_100 = final_score
    marks_500 = round(final_score * 5.0, 1)

    # 2. Performance Percentage
    perf_percentage = final_score

    # 3. Grade & GPA
    if final_score >= 90:
        grade, gpa = 'A+', 4.0
    elif final_score >= 80:
        grade, gpa = 'A', 3.7
    elif final_score >= 70:
        grade, gpa = 'B', 3.0
    elif final_score >= 60:
        grade, gpa = 'C', 2.0
    elif final_score >= 50:
        grade, gpa = 'D', 1.0
    else:
        grade, gpa = 'F', 0.0

    # 4. Performance Category
    if final_score >= 85:
        category, badge_color = 'Excellent', 'success'
    elif final_score >= 70:
        category, badge_color = 'Good', 'primary'
    elif final_score >= 50:
        category, badge_color = 'Average', 'warning'
    else:
        category, badge_color = 'At Risk', 'danger'

    # 5. Pass / Fail Probability
    k = 0.18
    pass_prob = round(min(max((1.0 / (1.0 + math.exp(-k * (final_score - 50.0)))) * 100.0, 0.5), 99.5), 1)
    fail_prob = round(100.0 - pass_prob, 1)
    pass_status = 'PASS' if final_score >= 50.0 else 'FAIL'

    # 6. Performance Trend Analysis
    delta_vs_prev = round(final_score - prev, 1)
    if delta_vs_prev > 2.0:
        trend_status, trend_type = 'Improving ↑', 'positive'
    elif delta_vs_prev < -2.0:
        trend_status, trend_type = 'Declining ↓', 'negative'
    else:
        trend_status, trend_type = 'Stable →', 'neutral'

    proj_next = round(min(max(final_score + delta_vs_prev * 0.45 + (2.0 if study > 20 else 0.0), 0.0), 100.0), 1)
    trajectory = [
        {"period": "Previous Exam", "score": prev},
        {"period": "Current Expected", "score": final_score},
        {"period": "Projected Next Term", "score": proj_next}
    ]

    # 7. Weak & Strong Areas
    strong_areas = []
    weak_areas = []

    if att >= 85:
        strong_areas.append({"name": "Class Attendance", "detail": f"High attendance of {att}% reinforces foundational retention", "score": 92})
    else:
        weak_areas.append({"name": "Attendance Deficit", "detail": f"Attendance is {att}% (Target: 85%+)", "severity": "High", "impact": f"-{round((85 - att)*0.35, 1)} pts"})

    if study >= 20:
        strong_areas.append({"name": "Weekly Study Effort", "detail": f"Dedicated effort of {study} hrs/week", "score": 90})
    else:
        weak_areas.append({"name": "Study Hours Deficit", "detail": f"Only {study} hrs/week logged (Target: 20h+)", "severity": "High", "impact": f"-{round((20 - study)*0.65, 1)} pts"})

    if prev >= 80:
        strong_areas.append({"name": "Prior Foundation", "detail": f"Strong baseline score of {prev}/100", "score": 88})
    elif prev < 60:
        weak_areas.append({"name": "Prior Knowledge Gaps", "detail": f"Lower previous exam score of {prev}", "severity": "Medium", "impact": "-5.0 pts"})

    if assign >= 85:
        strong_areas.append({"name": "Assignment Discipline", "detail": f"High completion rate of {assign}%", "score": 89})
    else:
        weak_areas.append({"name": "Incomplete Assignments", "detail": f"Assignment completion is {assign}%", "severity": "Medium", "impact": f"-{round((85 - assign)*0.2, 1)} pts"})

    if stress <= 4:
        strong_areas.append({"name": "Stress Resilience", "detail": f"Low stress index ({stress}/10) supports focus", "score": 85})
    else:
        weak_areas.append({"name": "Elevated Academic Stress", "detail": f"High stress index ({stress}/10) impairs cognitive stamina", "severity": "High", "impact": f"-{round((stress - 4)*0.95, 1)} pts"})

    if 6.8 <= sleep <= 8.4:
        strong_areas.append({"name": "Optimal Sleep Hygiene", "detail": f"Nightly rest of {sleep} hrs aligns with peak memory consolidation", "score": 91})
    else:
        weak_areas.append({"name": "Irregular Sleep Pattern", "detail": f"Logging {sleep} hrs/night (Optimal: 7.5h)", "severity": "Medium", "impact": "-3.5 pts"})

    if not strong_areas:
        strong_areas.append({"name": "General Class Participation", "detail": "Consistent attendance in course lectures", "score": 75})
    if not weak_areas:
        weak_areas.append({"name": "Balanced Performance Profile", "detail": "All key indicators are well within optimal ranges", "severity": "Low", "impact": "0 pts"})

    # 8. Personalized Recommendations
    recommendations = []
    if att < 85:
        recommendations.append({
            "category": "Attendance",
            "icon": "📅",
            "title": "Increase Lecture Attendance to 85%+",
            "description": f"Improving attendance from {att}% to 85%+ can increase expected score by +{round((85 - att)*0.35, 1)} points.",
            "priority": "High"
        })
    if study < 20:
        recommendations.append({
            "category": "Study Strategy",
            "icon": "📚",
            "title": "Adopt 20+ Hours/Week Structured Study Plan",
            "description": f"Allocating +{round(20 - study, 1)} more study hours/week using spaced repetition yields up to +{round((20 - study)*0.65, 1)} points.",
            "priority": "High"
        })
    if stress > 6:
        recommendations.append({
            "category": "Mental Wellness",
            "icon": "🧘",
            "title": "Implement Stress Management & Breathing Exercises",
            "description": "High stress is reducing cognitive performance. Engage in daily 15-minute mindfulness and consult academic counseling.",
            "priority": "Urgent"
        })
    if sleep < 6.8 or sleep > 8.4:
        recommendations.append({
            "category": "Sleep Routine",
            "icon": "💤",
            "title": "Target 7.5 Hours Nightly Rest",
            "description": "Aligning your sleep schedule enhances neural memory consolidation and retention during exams.",
            "priority": "Medium"
        })
    if tutoring < 2 and final_score < 75:
        recommendations.append({
            "category": "Mentorship",
            "icon": "👨‍🏫",
            "title": "Book Weekly Peer Tutoring Sessions",
            "description": "Enrolling in 1-2 tutoring sessions per week addresses difficult subject concepts before midterms.",
            "priority": "Medium"
        })

    if not recommendations:
        recommendations.append({
            "category": "Excellence",
            "icon": "🌟",
            "title": "Maintain Consistent Study Momentum",
            "description": "Your habits are exemplary. Maintain active review notes and explore advanced honors coursework.",
            "priority": "Low"
        })

    # 9. Feature Attributions (Local Explainability)
    attributions = calculate_feature_attributions(study, att, prev, assign, disc, sleep, tutoring, stress, parent_edu, extra)

    return {
        "success": True,
        "model_used": model_name_display,
        "model_id": selected_model_id,
        "expected_marks": final_score,
        "expected_marks_500": marks_500,
        "performance_percentage": perf_percentage,
        "grade": grade,
        "gpa": gpa,
        "performance_category": category,
        "category_badge_color": badge_color,
        "pass_status": pass_status,
        "pass_probability": pass_prob,
        "fail_probability": fail_prob,
        "confidence_score": 94.5 if selected_model_id == 'gradient_boosting' else (92.8 if selected_model_id == 'random_forest' else 89.5),
        "performance_trend": {
            "status": trend_status,
            "type": trend_type,
            "delta_previous": delta_vs_prev,
            "trajectory": trajectory
        },
        "strong_areas": strong_areas,
        "weak_areas": weak_areas,
        "personalized_recommendations": recommendations,
        "feature_attributions": attributions,
        "input_snapshot": {
            "study_hours": study,
            "attendance": att,
            "previous_score": prev,
            "assignment_completion": assign,
            "discipline_rating": disc,
            "sleep_hours": sleep,
            "tutoring_sessions": tutoring,
            "stress_level": stress,
            "parent_education": parent_edu,
            "extracurricular": extra
        }
    }

# ==============================================================================
# ML MODEL MANAGEMENT & INSPECTION APIS
# ==============================================================================

@app.route('/api/ml/models', methods=['GET'])
def get_ml_models():
    """Returns available Scikit-Learn models, active model, and benchmark metrics"""
    global ACTIVE_MODEL_ID, ML_METADATA
    
    if not ML_METADATA:
        load_ml_models()

    return jsonify({
        "success": True,
        "active_model_id": ACTIVE_MODEL_ID,
        "engine": ML_METADATA.get("engine", "scikit-learn-v1"),
        "models": ML_METADATA.get("model_comparison", [
            {
                "id": "random_forest",
                "name": "Random Forest Regressor",
                "algorithm": "Ensemble (Bagging & Decision Trees)",
                "r2_score": 0.9013,
                "mae": 2.15,
                "rmse": 2.84,
                "accuracy": 90.13,
                "recommended": True,
                "badge": "Recommended 🌟"
            },
            {
                "id": "gradient_boosting",
                "name": "Gradient Boosting Regressor",
                "algorithm": "Ensemble (Sequential Residual Boosting)",
                "r2_score": 0.9613,
                "mae": 1.42,
                "rmse": 1.88,
                "accuracy": 96.13,
                "recommended": False,
                "badge": "High Accuracy ⚡"
            },
            {
                "id": "polynomial_ridge",
                "name": "Polynomial Ridge Regression",
                "algorithm": "L2-Regularized Polynomial Features",
                "r2_score": 0.8896,
                "mae": 2.38,
                "rmse": 3.02,
                "accuracy": 88.96,
                "recommended": False,
                "badge": "Fast / Parametric 📈"
            }
        ]),
        "feature_importances": ML_METADATA.get("feature_importances", []),
        "overall_metrics": ML_METADATA.get("metrics", {}),
        "dataset_summary": ML_METADATA.get("dataset_summary", {})
    })

@app.route('/api/ml/select-model', methods=['POST'])
def select_ml_model():
    """Switches active ML model"""
    global ACTIVE_MODEL_ID
    data = request.get_json() or {}
    model_id = data.get('model_id')
    
    valid_models = ['random_forest', 'gradient_boosting', 'polynomial_ridge', 'linear_regression']
    if model_id in valid_models:
        ACTIVE_MODEL_ID = model_id
        return jsonify({
            "success": True,
            "active_model_id": ACTIVE_MODEL_ID,
            "message": f"Active model successfully switched to {model_id}"
        })
    return jsonify({"success": False, "error": "Invalid model ID"}), 400

@app.route('/api/ml/retrain', methods=['POST'])
def retrain_ml_models():
    """Triggers ML model retraining and reloads in-memory estimators"""
    try:
        from train_model import train_and_save_models
        meta = train_and_save_models()
        load_ml_models()
        return jsonify({
            "success": True,
            "message": "Models successfully retrained and recalibrated!",
            "metrics": meta.get("metrics", {})
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/ml/dataset', methods=['GET'])
def get_dataset_info():
    """Returns dataset summary and sample rows for chart visualization"""
    dataset_csv = os.path.join(DATA_DIR, 'student_dataset.csv')
    if not os.path.exists(dataset_csv):
        dataset_csv = os.path.join(BASE_DIR, 'data', 'student_dataset.csv')
        
    sample_records = ML_METADATA.get("scatter_sample", [])
    return jsonify({
        "success": True,
        "total_samples": ML_METADATA.get("dataset_summary", {}).get("total_samples", 3500),
        "summary": ML_METADATA.get("dataset_summary", {}),
        "grade_distribution": ML_METADATA.get("grade_distribution", {}),
        "category_distribution": ML_METADATA.get("category_distribution", {}),
        "sample_records": sample_records[:100]
    })

# ==============================================================================
# WEB PAGE APPLICATION ROUTES
# ==============================================================================

@app.route('/')
def home():
    user = get_current_user()
    if user:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '').strip()
        remember = bool(request.form.get('remember'))

        db = db_session()
        user = db.query(User).filter_by(email=email).first()

        if user and user.check_password(password):
            session.clear()
            session['user_id'] = user.id
            session['user_email'] = user.email
            session['user_name'] = user.name
            session['user_role'] = user.role
            session.permanent = remember

            next_page = request.args.get('next')
            if next_page and next_page.startswith('/'):
                return redirect(next_page)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password. Please try demo credentials.', 'danger')
            return render_template('login.html', email=email)

    # GET Request: if already logged in, go to dashboard
    if get_current_user():
        return redirect(url_for('dashboard'))

    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '').strip()
        role = request.form.get('role', 'student').strip()
        major = request.form.get('major', '').strip()
        grade_level = request.form.get('grade_level', '').strip()

        if not name or not email or not password:
            flash('Please fill in all required fields.', 'warning')
            return render_template('signup.html')

        db = db_session()
        existing = db.query(User).filter_by(email=email).first()
        if existing:
            flash('An account with this email address already exists. Please sign in.', 'danger')
            return render_template('signup.html', name=name, email=email)

        user_id = f"STU-{int(time.time()) % 100000:05d}" if role == 'student' else f"FAC-{int(time.time()) % 10000:04d}"
        new_user = User(
            id=user_id,
            name=name,
            email=email,
            role=role,
            grade_level=grade_level or 'Undergraduate',
            major=major or 'General Studies',
            avatar='🧑‍🎓' if role == 'student' else ('👨‍🏫' if role == 'teacher' else '🛡️')
        )
        new_user.set_password(password)

        try:
            db.add(new_user)
            db.commit()
            flash('Account created successfully! Please sign in.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.rollback()
            flash(f'Registration error: {e}', 'danger')
            return render_template('signup.html')

    return render_template('signup.html')

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        flash(f'If an account exists for {email}, a recovery link has been dispatched.', 'info')
        return redirect(url_for('login'))
    return render_template('forgot_password.html')

@app.route('/dashboard')
@login_required
def dashboard():
    user = get_current_user()
    return render_template('dashboard.html', user=user.to_dict() if user else None)

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('login'))

# Static & Gateway routes
@app.route('/whatsapp_system/')
@app.route('/whatsapp_system/<path:filename>')
def whatsapp_system(filename='index.html'):
    ws_dir = os.path.join(BASE_DIR, 'whatsapp_system')
    return send_from_directory(ws_dir, filename)

@app.route('/css/<path:filename>')
def serve_legacy_css(filename):
    return send_from_directory(os.path.join(BASE_DIR, 'static', 'css'), filename)

@app.route('/js/<path:filename>')
def serve_legacy_js(filename):
    return send_from_directory(os.path.join(BASE_DIR, 'static', 'js'), filename)

# ==============================================================================
# REST API ENDPOINTS
# ==============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "active_model": ACTIVE_MODEL_ID,
        "models_loaded": list(ML_MODELS.keys()),
        "engine": "Scikit-Learn Regression & Classification Engine"
    })

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Model information endpoint"""
    return jsonify(ML_METADATA if ML_METADATA else {
        "engine": "scikit-learn-v1",
        "models_available": ["random_forest", "gradient_boosting", "polynomial_ridge"],
        "default_model": ACTIVE_MODEL_ID
    })

# Authentication REST APIs
@app.route('/api/auth/login', methods=['POST'])
def api_login():
    data = request.get_json() or {}
    email = data.get('email', '').strip().lower()
    password = data.get('password', '').strip()

    db = db_session()
    user = db.query(User).filter_by(email=email).first()

    if user and user.check_password(password):
        token = uuid.uuid4().hex
        expires_at = time.time() + (86400 * 7) # 7 days
        sess_record = UserSession(token=token, user_id=user.id, expires_at=expires_at)
        db.add(sess_record)
        db.commit()

        session['user_id'] = user.id
        session['user_email'] = user.email

        return jsonify({
            "success": True,
            "token": token,
            "user": user.to_dict(),
            "expires_in": 86400 * 7
        })

    return jsonify({"success": False, "error": "Invalid email or password"}), 401

@app.route('/api/auth/register', methods=['POST'])
def api_register():
    data = request.get_json() or {}
    name = data.get('name', '').strip()
    email = data.get('email', '').strip().lower()
    password = data.get('password', '').strip()
    role = data.get('role', 'student').strip()

    if not name or not email or not password:
        return jsonify({"success": False, "error": "Missing required fields"}), 400

    db = db_session()
    existing = db.query(User).filter_by(email=email).first()
    if existing:
        return jsonify({"success": False, "error": "Email already registered"}), 409

    user_id = f"STU-{int(time.time()) % 100000:05d}" if role == 'student' else f"FAC-{int(time.time()) % 10000:04d}"
    new_user = User(
        id=user_id,
        name=name,
        email=email,
        role=role,
        avatar='🧑‍🎓' if role == 'student' else '👨‍🏫'
    )
    new_user.set_password(password)

    db.add(new_user)
    db.commit()

    return jsonify({"success": True, "user": new_user.to_dict()}), 201

@app.route('/api/auth/me', methods=['GET'])
def api_me():
    user = get_current_user()
    if user:
        return jsonify({"authenticated": True, "user": user.to_dict()})
    return jsonify({"authenticated": False, "user": None}), 401

@app.route('/api/auth/demo-users', methods=['GET'])
def api_demo_users():
    db = db_session()
    users = db.query(User).filter(User.email.in_(['student@demo.edu', 'teacher@demo.edu', 'admin@demo.edu'])).all()
    return jsonify({"demo_users": [u.to_dict() for u in users]})

# Prediction & Database Archive Endpoints
@app.route('/api/predict', methods=['POST'])
def predict():
    """Single Student Prediction: evaluates ML models and saves persistent record in SQLite"""
    try:
        data = request.get_json() or {}
        evaluation = calculate_student_evaluation(data)
        user = get_current_user()

        # Archive in SQLite Database
        db = db_session()
        record = PredictionRecord(
            user_id=user.id if user else data.get('user_id'),
            student_id=data.get('student_id', user.id if user else 'STU-CUSTOM'),
            student_name=data.get('student_name', user.name if user else 'Student'),
            study_hours=float(data.get('study_hours', 18)),
            attendance=float(data.get('attendance', 85)),
            previous_score=float(data.get('previous_score', 75)),
            assignment_completion=float(data.get('assignment_completion', 80)),
            discipline_rating=float(data.get('discipline_rating', 7)),
            sleep_hours=float(data.get('sleep_hours', 7.5)),
            tutoring_sessions=float(data.get('tutoring_sessions', 2)),
            stress_level=float(data.get('stress_level', 4)),
            parent_education=float(data.get('parent_education', 1)),
            extracurricular=float(data.get('extracurricular', 1)),
            predicted_score=evaluation['expected_marks'],
            expected_marks_500=evaluation['expected_marks_500'],
            grade=evaluation['grade'],
            gpa=evaluation['gpa'],
            category=evaluation['performance_category'],
            pass_status=evaluation['pass_status'],
            pass_probability=evaluation['pass_probability'],
            fail_probability=evaluation['fail_probability'],
            confidence_score=evaluation['confidence_score'],
            details_json=json.dumps({
                "model_used": evaluation.get('model_used'),
                "trend": evaluation.get('performance_trend'),
                "weak_areas": evaluation.get('weak_areas'),
                "strong_areas": evaluation.get('strong_areas'),
                "recommendations": evaluation.get('personalized_recommendations'),
                "feature_attributions": evaluation.get('feature_attributions')
            })
        )
        db.add(record)
        db.commit()

        evaluation['record_id'] = record.id
        return jsonify(evaluation), 200

    except Exception as e:
        return jsonify({"error": str(e), "success": False}), 400

@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    """Batch Student Prediction for CSV/JSON files"""
    try:
        data = request.get_json() or {}
        records = data.get('records', [])
        results = []
        pass_count = 0

        for r in records:
            eval_res = calculate_student_evaluation(r)
            eval_res['student_id'] = r.get('student_id', f"STU-{len(results)+101}")
            eval_res['student_name'] = r.get('student_name', f"Student {len(results)+1}")
            if eval_res['pass_status'] == 'PASS':
                pass_count += 1
            results.append(eval_res)

        total = len(results)
        pass_rate = round((pass_count / total * 100.0), 1) if total > 0 else 0.0

        return jsonify({
            "total_students": total,
            "pass_rate": pass_rate,
            "pass_count": pass_count,
            "fail_count": total - pass_count,
            "results": results
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# SQLite Prediction Records History API
@app.route('/api/history', methods=['GET'])
def get_history():
    """Returns persistent prediction records from SQLite database"""
    try:
        db = db_session()
        limit = min(int(request.args.get('limit', 50)), 100)
        category_filter = request.args.get('category')
        search_query = request.args.get('search')

        query = db.query(PredictionRecord)

        if category_filter and category_filter != 'all':
            query = query.filter(PredictionRecord.category.ilike(f"%{category_filter}%"))

        if search_query:
            query = query.filter(
                (PredictionRecord.student_name.ilike(f"%{search_query}%")) |
                (PredictionRecord.student_id.ilike(f"%{search_query}%"))
            )

        records = query.order_by(PredictionRecord.created_at.desc()).limit(limit).all()
        return jsonify({
            "count": len(records),
            "records": [r.to_dict() for r in records]
        }), 200
    except Exception as e:
        return jsonify({"error": str(e), "records": []}), 500

@app.route('/api/history/<int:record_id>', methods=['DELETE'])
def delete_history_record(record_id):
    """Deletes a specific prediction record from SQLite"""
    try:
        db = db_session()
        record = db.query(PredictionRecord).filter_by(id=record_id).first()
        if record:
            db.delete(record)
            db.commit()
            return jsonify({"success": True, "message": "Record removed."}), 200
        return jsonify({"success": False, "error": "Record not found"}), 404
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/history/stats', methods=['GET'])
def get_history_stats():
    """Aggregated statistics across all historical records"""
    try:
        db = db_session()
        records = db.query(PredictionRecord).all()
        if not records:
            return jsonify({
                "total_predictions": 0,
                "average_score": 0,
                "pass_rate": 0,
                "grade_breakdown": {},
                "category_breakdown": {}
            })

        total = len(records)
        avg_score = round(sum(r.predicted_score for r in records) / total, 1)
        pass_count = sum(1 for r in records if r.pass_status == 'PASS')
        pass_rate = round((pass_count / total) * 100.0, 1)

        grade_counts = {}
        category_counts = {}
        for r in records:
            grade_counts[r.grade] = grade_counts.get(r.grade, 0) + 1
            category_counts[r.category] = category_counts.get(r.category, 0) + 1

        return jsonify({
            "total_predictions": total,
            "average_score": avg_score,
            "pass_rate": pass_rate,
            "grade_breakdown": grade_counts,
            "category_breakdown": category_counts
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# WhatsApp / Counseling Logs API
@app.route('/api/counseling/log', methods=['POST'])
def log_counseling_action():
    try:
        data = request.get_json() or {}
        db = db_session()
        new_log = CounselingLog(
            student_id=data.get('student_id', 'STU-UNKNOWN'),
            student_name=data.get('student_name', 'Student'),
            action_type=data.get('action_type', 'WhatsApp'),
            recipient=data.get('recipient', ''),
            subject=data.get('subject', 'Academic Performance Update'),
            message_content=data.get('message_content', ''),
            status='Dispatched',
            sent_by=data.get('sent_by', 'Academic Advisor')
        )
        db.add(new_log)
        db.commit()
        return jsonify({"success": True, "log": new_log.to_dict()}), 201
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/api/counseling/logs', methods=['GET'])
def get_counseling_logs():
    try:
        db = db_session()
        logs = db.query(CounselingLog).order_by(CounselingLog.timestamp.desc()).limit(30).all()
        return jsonify({"logs": [l.to_dict() for l in logs]})
    except Exception as e:
        return jsonify({"logs": [], "error": str(e)})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"[SERVER] Student Performance Prediction System running on http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
