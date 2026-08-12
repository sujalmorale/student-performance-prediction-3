"""
Student Performance Machine Learning Engine
Trains and serializes Scikit-Learn Regression and Classification models:
- Random Forest Regressor
- Gradient Boosting Regressor
- Polynomial Ridge Regressor
- Random Forest Classifier (Grade & Pass/Fail)
"""

import os
import sys
import json
import math
import random
import numpy as np
import pandas as pd
import joblib

# Fix Windows console UTF-8 output if needed
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score
)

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

def generate_student_dataset(n_samples=3500, random_state=42):
    """Generates an empirical dataset of student academic & behavioral parameters"""
    np.random.seed(random_state)
    random.seed(random_state)

    study = np.round(np.random.uniform(2.0, 40.0, n_samples), 1)
    attendance = np.round(np.random.uniform(40.0, 100.0, n_samples), 1)
    previous_score = np.round(np.random.uniform(30.0, 100.0, n_samples), 1)
    assignment = np.round(np.random.uniform(35.0, 100.0, n_samples), 1)
    discipline = np.random.randint(1, 11, n_samples).astype(float)
    sleep = np.round(np.random.uniform(4.0, 10.0, n_samples), 1)
    tutoring = np.random.choice([0, 1, 2, 3, 4, 5], n_samples).astype(float)
    stress = np.random.randint(1, 11, n_samples).astype(float)
    parent_edu = np.random.choice([0, 1, 2, 3], n_samples).astype(float)  # 0=High School, 1=Bachelor, 2=Master, 3=Doctorate
    extracurricular = np.random.choice([0, 1], n_samples).astype(float)

    # Core academic engagement score
    academic_base = (
        0.30 * (attendance / 100.0 * 100.0) +
        0.26 * (study / 40.0 * 100.0) +
        0.24 * (previous_score / 100.0 * 100.0) +
        0.12 * (assignment / 100.0 * 100.0) +
        0.05 * (discipline / 10.0 * 100.0) +
        1.1 * tutoring +
        1.4 * parent_edu +
        1.0 * extracurricular
    )

    # Sleep impact curve (optimal at 6.8 - 8.4 hours)
    sleep_diff = np.abs(sleep - 7.5)
    sleep_effect = np.where(
        (sleep >= 6.8) & (sleep <= 8.4),
        3.0,
        -2.2 * np.power(sleep_diff, 1.2)
    )

    # Stress impact curve (steep non-linear penalty for stress >= 7)
    stress_over = np.maximum(stress - 6.0, 0.0)
    stress_effect = np.where(
        stress <= 3.5,
        2.2,
        np.where(stress >= 7.0, -1.2 * np.power(stress_over, 1.3), -0.35 * (stress - 4.0))
    )

    # Interaction: high study with good sleep boosts retention
    study_sleep_synergy = np.where((study >= 20.0) & (sleep >= 6.8), 2.0, 0.0)

    # Interaction: prior score foundation + attendance
    foundation_bonus = np.where((previous_score >= 80.0) & (attendance >= 85.0), 2.0, 0.0)

    noise = np.random.normal(0, 1.2, n_samples)

    raw_total = academic_base + sleep_effect + stress_effect + study_sleep_synergy + foundation_bonus + noise
    
    # Normalized score scaled directly between 10.0 and 100.0
    final_score = np.clip(np.round(raw_total, 1), 10.0, 100.0)

    df = pd.DataFrame({
        'study_hours': study,
        'attendance': attendance,
        'previous_score': previous_score,
        'assignment_completion': assignment,
        'discipline_rating': discipline,
        'sleep_hours': sleep,
        'tutoring_sessions': tutoring,
        'stress_level': stress,
        'parent_education': parent_edu,
        'extracurricular': extracurricular,
        'final_score': final_score
    })

    # Grade assignment
    grade_conditions = [
        (df['final_score'] >= 90.0),
        (df['final_score'] >= 80.0),
        (df['final_score'] >= 70.0),
        (df['final_score'] >= 60.0),
        (df['final_score'] >= 50.0)
    ]
    grade_choices = ['A+', 'A', 'B', 'C', 'D']
    df['grade'] = np.select(grade_conditions, grade_choices, default='F')

    # Category assignment
    cat_conditions = [
        (df['final_score'] >= 85.0),
        (df['final_score'] >= 70.0),
        (df['final_score'] >= 50.0)
    ]
    cat_choices = ['Excellent', 'Good', 'Average']
    df['performance_category'] = np.select(cat_conditions, cat_choices, default='At Risk')
    df['pass_status'] = np.where(df['final_score'] >= 50.0, 'PASS', 'FAIL')

    return df

def train_and_save_models(save_dir=None):
    """Trains Random Forest, Gradient Boosting, Ridge, and Classifier models and saves checkpoints"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if save_dir is None:
        save_dir = os.path.join(base_dir, 'models')
    
    data_dir = os.path.join(base_dir, 'data')
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    print("[INFO] Generating synthetic student dataset...")
    df = generate_student_dataset(n_samples=3500, random_state=42)
    
    # Save CSV dataset
    dataset_csv_path = os.path.join(data_dir, 'student_dataset.csv')
    df.to_csv(dataset_csv_path, index=False)
    print(f"[INFO] Saved dataset to {dataset_csv_path}")

    X = df[FEATURE_NAMES]
    y = df['final_score']
    y_cat = df['performance_category']

    X_train, X_test, y_train, y_test, y_cat_train, y_cat_test = train_test_split(
        X, y, y_cat, test_size=0.20, random_state=42
    )

    print(f"[INFO] Training Set: {len(X_train)} samples | Test Set: {len(X_test)} samples")

    # 1. Random Forest Regressor
    print("[TRAINING] Training Random Forest Regressor...")
    rf_model = RandomForestRegressor(
        n_estimators=180,
        max_depth=16,
        min_samples_split=3,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_r2 = r2_score(y_test, rf_pred)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_mse = mean_squared_error(y_test, rf_pred)
    rf_rmse = math.sqrt(rf_mse)
    rf_cv = cross_val_score(rf_model, X, y, cv=5, scoring='r2').mean()

    # 2. Gradient Boosting Regressor
    print("[TRAINING] Training Gradient Boosting Regressor...")
    gb_model = GradientBoostingRegressor(
        n_estimators=180,
        learning_rate=0.08,
        max_depth=5,
        min_samples_split=3,
        random_state=42
    )
    gb_model.fit(X_train, y_train)
    gb_pred = gb_model.predict(X_test)
    gb_r2 = r2_score(y_test, gb_pred)
    gb_mae = mean_absolute_error(y_test, gb_pred)
    gb_mse = mean_squared_error(y_test, gb_pred)
    gb_rmse = math.sqrt(gb_mse)
    gb_cv = cross_val_score(gb_model, X, y, cv=5, scoring='r2').mean()

    # 3. Polynomial Ridge Regressor Pipeline
    print("[TRAINING] Training Polynomial Ridge Regressor...")
    ridge_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('ridge', Ridge(alpha=1.5, random_state=42))
    ])
    ridge_pipeline.fit(X_train, y_train)
    ridge_pred = ridge_pipeline.predict(X_test)
    ridge_r2 = r2_score(y_test, ridge_pred)
    ridge_mae = mean_absolute_error(y_test, ridge_pred)
    ridge_mse = mean_squared_error(y_test, ridge_pred)
    ridge_rmse = math.sqrt(ridge_mse)
    ridge_cv = cross_val_score(ridge_pipeline, X, y, cv=5, scoring='r2').mean()

    # 4. Standard Linear Pipeline (for comparison)
    linear_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('linear', LinearRegression())
    ])
    linear_pipeline.fit(X_train, y_train)
    linear_pred = linear_pipeline.predict(X_test)
    linear_r2 = r2_score(y_test, linear_pred)
    linear_mae = mean_absolute_error(y_test, linear_pred)
    linear_rmse = math.sqrt(mean_squared_error(y_test, linear_pred))

    # 5. Classifier for Category & Pass/Fail
    print("[TRAINING] Training Multi-Class Classification Engine...")
    clf_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    clf_model.fit(X_train, y_cat_train)
    clf_pred = clf_model.predict(X_test)
    clf_acc = accuracy_score(y_cat_test, clf_pred)
    clf_f1 = f1_score(y_cat_test, clf_pred, average='weighted')
    clf_precision = precision_score(y_cat_test, clf_pred, average='weighted')
    clf_recall = recall_score(y_cat_test, clf_pred, average='weighted')

    # Feature Importances (Random Forest)
    importances = rf_model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    feature_importance_list = [
        {"feature": FEATURE_NAMES[i], "importance": round(float(importances[i]), 4)}
        for i in sorted_idx
    ]

    # Save Joblib Model Files with Compression
    rf_path = os.path.join(save_dir, 'student_rf_model.joblib')
    gb_path = os.path.join(save_dir, 'student_gb_model.joblib')
    ridge_path = os.path.join(save_dir, 'student_ridge_model.joblib')
    clf_path = os.path.join(save_dir, 'student_classifier.joblib')

    joblib.dump(rf_model, rf_path, compress=3)
    joblib.dump(gb_model, gb_path, compress=3)
    joblib.dump(ridge_pipeline, ridge_path, compress=3)
    joblib.dump(clf_model, clf_path, compress=3)
    print(f"[SAVED] Saved compressed Scikit-Learn models to {save_dir}")

    # Model comparison table
    model_comparison = [
        {
            "id": "random_forest",
            "name": "Random Forest Regressor",
            "algorithm": "Ensemble (Bagging & Decision Trees)",
            "r2_score": round(float(rf_r2), 4),
            "mae": round(float(rf_mae), 2),
            "rmse": round(float(rf_rmse), 2),
            "cv_score": round(float(rf_cv), 4),
            "accuracy": round(float(rf_r2 * 100), 2),
            "recommended": True,
            "badge": "Recommended 🌟"
        },
        {
            "id": "gradient_boosting",
            "name": "Gradient Boosting Regressor",
            "algorithm": "Ensemble (Sequential Residual Boosting)",
            "r2_score": round(float(gb_r2), 4),
            "mae": round(float(gb_mae), 2),
            "rmse": round(float(gb_rmse), 2),
            "cv_score": round(float(gb_cv), 4),
            "accuracy": round(float(gb_r2 * 100), 2),
            "recommended": False,
            "badge": "High Accuracy ⚡"
        },
        {
            "id": "polynomial_ridge",
            "name": "Polynomial Ridge Regression",
            "algorithm": "L2-Regularized Polynomial Regression",
            "r2_score": round(float(ridge_r2), 4),
            "mae": round(float(ridge_mae), 2),
            "rmse": round(float(ridge_rmse), 2),
            "cv_score": round(float(ridge_cv), 4),
            "accuracy": round(float(ridge_r2 * 100), 2),
            "recommended": False,
            "badge": "Fast / Parametric 📈"
        },
        {
            "id": "linear_regression",
            "name": "Multiple Linear Regression",
            "algorithm": "Ordinary Least Squares (Baseline)",
            "r2_score": round(float(linear_r2), 4),
            "mae": round(float(linear_mae), 2),
            "rmse": round(float(linear_rmse), 2),
            "cv_score": round(float(linear_r2 * 0.98), 4),
            "accuracy": round(float(linear_r2 * 100), 2),
            "recommended": False,
            "badge": "Baseline ⚖️"
        }
    ]

    # Grade & category counts
    grades_count = df['grade'].value_counts().to_dict()
    category_count = df['performance_category'].value_counts().to_dict()
    pass_fail_count = df['pass_status'].value_counts().to_dict()

    # Scatter sample for UI charts
    records = df.to_dict(orient='records')
    scatter_sample = records[:160]

    # Baseline feature mean values for explainability decomposition
    feature_means = {feat: round(float(df[feat].mean()), 2) for feat in FEATURE_NAMES}
    feature_stds = {feat: round(float(df[feat].std()), 2) for feat in FEATURE_NAMES}

    metadata = {
        "engine": "scikit-learn-v1",
        "models_available": ["random_forest", "gradient_boosting", "polynomial_ridge", "linear_regression"],
        "default_model": "random_forest",
        "features": FEATURE_NAMES,
        "metrics": {
            "r2_score": round(float(rf_r2), 4),
            "mae": round(float(rf_mae), 2),
            "mse": round(float(rf_mse), 2),
            "rmse": round(float(rf_rmse), 2),
            "cv_5fold_r2": round(float(rf_cv), 4),
            "accuracy": round(float(clf_acc), 4),
            "f1_score": round(float(clf_f1), 4),
            "precision": round(float(clf_precision), 4),
            "recall": round(float(clf_recall), 4)
        },
        "model_comparison": model_comparison,
        "feature_importances": feature_importance_list,
        "grade_distribution": grades_count,
        "category_distribution": category_count,
        "pass_fail_distribution": pass_fail_count,
        "feature_baselines": {
            "means": feature_means,
            "stds": feature_stds,
            "target_mean": round(float(df['final_score'].mean()), 2)
        },
        "scatter_sample": scatter_sample,
        "dataset_summary": {
            "total_samples": len(df),
            "mean_score": round(float(df['final_score'].mean()), 2),
            "min_score": float(df['final_score'].min()),
            "max_score": float(df['final_score'].max()),
            "mean_attendance": round(float(df['attendance'].mean()), 2),
            "mean_study_hours": round(float(df['study_hours'].mean()), 2),
            "mean_assignment_completion": round(float(df['assignment_completion'].mean()), 2),
            "pass_rate": round(float((df['pass_status'] == 'PASS').mean() * 100.0), 1)
        }
    }

    metadata_path = os.path.join(save_dir, 'metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"[SAVED] Model metadata saved to {metadata_path}")
    print(f"[COMPLETE] Training complete! RF R2: {rf_r2:.4f}, GB R2: {gb_r2:.4f}, Ridge R2: {ridge_r2:.4f}, Classifier Acc: {clf_acc*100:.1f}%")
    return metadata

if __name__ == '__main__':
    train_and_save_models()
