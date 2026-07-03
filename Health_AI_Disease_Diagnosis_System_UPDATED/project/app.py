"""
================================================================================
  Health Diagnosis System — Main Flask Application (ENHANCED)
  Auto-retrains models if pickle version mismatch detected.
================================================================================
"""

import os, sys, json, warnings, numpy as np, pandas as pd, joblib
from datetime import datetime

from flask import (Flask, render_template, request, redirect,
                   session, url_for, flash, send_file, jsonify)
from werkzeug.security import generate_password_hash, check_password_hash

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'hds_secret_key_change_in_production_2024'

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'model')


# ── Auto-retrain if models fail to load ──────────────────────────────────────

def _retrain_all():
    """Retrain all models on current machine's library versions."""
    print("[SETUP] Retraining models for your environment...")
    try:
        import train_all
        train_all.train_diabetes()
        train_all.train_breast_cancer()
        train_all.train_liver()
        print("[SETUP] All models retrained successfully.")
        return True
    except Exception as e:
        print(f"[ERROR] Retraining failed: {e}")
        return False


def _load_model_safe(disease, filename):
    path = os.path.join(MODEL_DIR, disease, filename)
    return joblib.load(path)


def _load_all_models():
    """Load models, auto-retrain if version mismatch."""
    global DM_MODEL, DM_SCALER, DM_FEATURES
    global BC_MODEL, BC_SCALER, BC_FEATURES
    global LV_MODEL, LV_SCALER, LV_FEATURES

    needs_retrain = False

    # Try loading each model
    try:
        DM_MODEL    = _load_model_safe('diabetes', 'model.pkl')
        DM_SCALER   = _load_model_safe('diabetes', 'scaler.pkl')
        DM_FEATURES = _load_model_safe('diabetes', 'feature_names.pkl')
        print("[OK] Diabetes model loaded")
    except Exception as e:
        print(f"[WARN] Diabetes model failed: {e}")
        DM_MODEL = DM_SCALER = DM_FEATURES = None
        needs_retrain = True

    try:
        BC_MODEL    = _load_model_safe('breast_cancer', 'model.pkl')
        BC_SCALER   = _load_model_safe('breast_cancer', 'scaler.pkl')
        BC_FEATURES = _load_model_safe('breast_cancer', 'feature_names.pkl')
        print("[OK] Breast Cancer model loaded")
    except Exception as e:
        print(f"[WARN] Breast Cancer model failed: {e}")
        BC_MODEL = BC_SCALER = BC_FEATURES = None
        needs_retrain = True

    try:
        LV_MODEL    = _load_model_safe('liver', 'model.pkl')
        LV_SCALER   = _load_model_safe('liver', 'scaler.pkl')
        LV_FEATURES = _load_model_safe('liver', 'feature_names.pkl')
        print("[OK] Liver model loaded")
    except Exception as e:
        print(f"[WARN] Liver Disease model failed: {e}")
        LV_MODEL = LV_SCALER = LV_FEATURES = None
        needs_retrain = True

    # Auto-retrain if any model failed
    if needs_retrain:
        print("\n[SETUP] Model version mismatch detected (likely NumPy/sklearn version difference).")
        print("[SETUP] Auto-retraining all models on your environment...\n")
        if _retrain_all():
            # Reload after retraining
            try:
                DM_MODEL    = _load_model_safe('diabetes', 'model.pkl')
                DM_SCALER   = _load_model_safe('diabetes', 'scaler.pkl')
                DM_FEATURES = _load_model_safe('diabetes', 'feature_names.pkl')
                print("[OK] Diabetes model loaded after retraining")
            except Exception as e:
                print(f"[ERROR] Diabetes still failed after retrain: {e}")
                DM_MODEL = DM_SCALER = DM_FEATURES = None

            try:
                BC_MODEL    = _load_model_safe('breast_cancer', 'model.pkl')
                BC_SCALER   = _load_model_safe('breast_cancer', 'scaler.pkl')
                BC_FEATURES = _load_model_safe('breast_cancer', 'feature_names.pkl')
                print("[OK] Breast Cancer model loaded after retraining")
            except Exception as e:
                print(f"[ERROR] Breast Cancer still failed after retrain: {e}")
                BC_MODEL = BC_SCALER = BC_FEATURES = None

            try:
                LV_MODEL    = _load_model_safe('liver', 'model.pkl')
                LV_SCALER   = _load_model_safe('liver', 'scaler.pkl')
                LV_FEATURES = _load_model_safe('liver', 'feature_names.pkl')
                print("[OK] Liver model loaded after retraining")
            except Exception as e:
                print(f"[ERROR] Liver still failed after retrain: {e}")
                LV_MODEL = LV_SCALER = LV_FEATURES = None


# Initialize globals then load
DM_MODEL = DM_SCALER = DM_FEATURES = None
BC_MODEL = BC_SCALER = BC_FEATURES = None
LV_MODEL = LV_SCALER = LV_FEATURES = None

_load_all_models()


# ── Imports ──────────────────────────────────────────────────────────────────

from database import (
    init_db, repair_db,
    get_user_by_email, get_user_by_id, create_user,
    get_all_users, delete_user, get_all_doctors,
    create_prediction, get_prediction_by_id,
    get_patient_predictions, get_all_predictions,
    update_prediction_status, update_prediction_pdf_path,
    assign_doctor_to_prediction,
    create_doctor_review, get_doctor_review, get_pending_reviews,
    create_notification,
    log_action, log_report_action,
    get_all_logs, get_user_stats,
    get_analytics_data,
    save_bmi, get_user_bmi_history, get_latest_bmi,
    delete_prediction,
)
from pdf_generator import generate_and_save_report
from recommendations import (
    get_risk_level, get_risk_color, get_risk_badge_class,
    generate_recommendations, calculate_bmi, calculate_diabetes_risk,
)
from localization import get_all_translations

# Initialize DB
init_db()
repair_db()

# ── Template Filters ──────────────────────────────────────────────────────────

@app.template_filter('format_date')
def format_date(value):
    if not value: return 'N/A'
    for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d'):
        try:
            return datetime.strptime(str(value), fmt).strftime('%b %d, %Y')
        except ValueError:
            pass
    return str(value)


@app.template_filter('format_datetime')
def format_datetime(value):
    if not value: return 'N/A'
    try:
        return datetime.strptime(str(value), '%Y-%m-%d %H:%M:%S').strftime('%b %d, %Y at %I:%M %p')
    except ValueError:
        return str(value)


# ── Context Processors ────────────────────────────────────────────────────────

@app.context_processor
def inject_globals():
    lang = session.get('lang', 'en')
    dark = session.get('dark_mode', False)
    t    = get_all_translations(lang)
    return dict(t=t, current_lang=lang, dark_mode=dark)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _safe_json(raw):
    try:
        return json.loads(raw) if raw else {}
    except Exception:
        return {}


def _require_role(role):
    if session.get('role') != role:
        flash(f'Access denied. {role.capitalize()} privileges required.', 'danger')
        return False
    return True


def _build_patient_data(patient_row, age='N/A', gender='N/A'):
    if patient_row:
        # Convert sqlite3.Row to dict if needed
        if hasattr(patient_row, 'keys'):
            patient_row = dict(patient_row)
        return {
            'name':       patient_row.get('name', 'Unknown'),
            'age':        age,
            'gender':     gender,
            'patient_id': f"P{patient_row.get('id', 0):05d}"
        }
    return {'name': 'Unknown', 'age': age, 'gender': gender, 'patient_id': 'N/A'}


def _build_diagnosis_data(pred, params, model_accuracy, disease_label,
                          risk_level=None, doctor_review=None, recommendations=None):
    # Convert sqlite3.Row to dict if needed
    if hasattr(pred, 'keys'):
        pred = dict(pred)
    prob = pred.get('probability') or 0
    conf = pred.get('confidence_score') or round(prob * 100, 2)
    d = {
        'report_id':      f"#DIAG-{datetime.now().year}-{pred.get('id','')}",
        'test_date':      pred.get('test_date') or datetime.now().strftime('%B %d, %Y'),
        'disease_type':   disease_label,
        'prediction':     pred.get('prediction_result', 'Unknown'),
        'confidence':     conf,
        'probability':    prob,
        'model_accuracy': model_accuracy,
        'parameters':     params,
        'ml_insights':    pred.get('ml_insights') or '',
        'status':         pred.get('status') or 'Pending',
        'risk_level':     risk_level or pred.get('risk_level') or 'Low Risk',
    }
    if doctor_review:
        d['doctor_review'] = doctor_review
    if recommendations:
        d['recommendations'] = recommendations
    return d


def _generate_pdf_safe(prediction_id, patient_data, diagnosis_data):
    try:
        pdf_path = generate_and_save_report(prediction_id, patient_data, diagnosis_data)
        update_prediction_pdf_path(prediction_id, pdf_path)
        return pdf_path
    except Exception as e:
        print(f"[WARN] PDF generation failed for prediction {prediction_id}: {e}")
        return None


# ── ML Prediction Functions ───────────────────────────────────────────────────

def predict_diabetes_ml(pregnancies, glucose, blood_pressure, skin_thickness,
                        insulin, bmi, diabetes_pedigree, age):
    def _cat(val, bins):
        for i, (lo, hi) in enumerate(zip(bins, bins[1:])):
            if lo <= val < hi: return i
        return len(bins) - 2

    feat = {
        'Pregnancies': pregnancies, 'Glucose': glucose, 'BloodPressure': blood_pressure,
        'SkinThickness': skin_thickness, 'Insulin': insulin, 'BMI': bmi,
        'DiabetesPedigreeFunction': diabetes_pedigree, 'Age': age,
        'BMI_Age': bmi * age, 'Glucose_BMI': glucose * bmi, 'Glucose_Age': glucose * age,
        'Glucose_Squared': glucose ** 2, 'BMI_Squared': bmi ** 2,
        'Age_Category':     _cat(age,     [0, 30, 45, 60, 200]),
        'BMI_Category':     _cat(bmi,     [0, 18.5, 25, 30, 200]),
        'Glucose_Category': _cat(glucose, [0, 100, 125, 200, 400]),
    }
    X = np.array([[feat[f] for f in DM_FEATURES]])
    X_scaled = DM_SCALER.transform(X)
    pred  = DM_MODEL.predict(X_scaled)[0]
    proba = float(DM_MODEL.predict_proba(X_scaled)[0][1])
    result = 'Positive' if pred == 1 else 'Negative'
    risk   = get_risk_level(proba)
    conf   = round(proba * 100, 2) if result == 'Positive' else round((1 - proba) * 100, 2)
    insights = (
        f"Blood Glucose={glucose} mg/dL, BMI={bmi} kg/m², Age={age} yrs, "
        f"Insulin={insulin} μU/mL, DPF={diabetes_pedigree:.3f}. "
        f"RandomForest prediction: {result} ({proba*100:.1f}% probability). Risk: {risk}."
    )
    return result, round(proba, 4), conf, risk, insights


def predict_breast_cancer_ml(radius_mean, texture_mean, perimeter_mean, area_mean,
                              smoothness_mean, compactness_mean, concavity_mean,
                              concave_points_mean, symmetry_mean, fractal_dimension_mean):
    values = [radius_mean, texture_mean, perimeter_mean, area_mean,
              smoothness_mean, compactness_mean, concavity_mean,
              concave_points_mean, symmetry_mean, fractal_dimension_mean]
    X = np.array([values])
    X_scaled = BC_SCALER.transform(X)
    pred  = BC_MODEL.predict(X_scaled)[0]
    proba = float(BC_MODEL.predict_proba(X_scaled)[0][1])
    result     = 'Malignant' if pred == 1 else 'Benign'
    confidence = proba if pred == 1 else (1.0 - proba)
    risk = get_risk_level(confidence)
    insights = (
        f"Cell nucleus — Radius={radius_mean}μm, Area={area_mean}μm², "
        f"Concavity={concavity_mean:.4f}, Concave Points={concave_points_mean:.4f}. "
        f"RandomForest: {result} ({confidence*100:.1f}% confidence). Risk: {risk}."
    )
    return result, round(proba, 4), round(confidence * 100, 2), risk, insights


def predict_liver_ml(age, gender, total_bilirubin, direct_bilirubin,
                     alkaline_phosphotase, alamine_aminotransferase,
                     aspartate_aminotransferase, total_protiens,
                     albumin, albumin_globulin_ratio):
    gender_enc = 1 if str(gender).lower() == 'male' else 0
    values = [age, gender_enc, total_bilirubin, direct_bilirubin,
              alkaline_phosphotase, alamine_aminotransferase,
              aspartate_aminotransferase, total_protiens,
              albumin, albumin_globulin_ratio]
    X = np.array([values])
    X_scaled = LV_SCALER.transform(X)
    pred  = LV_MODEL.predict(X_scaled)[0]
    proba = float(LV_MODEL.predict_proba(X_scaled)[0][1])
    result = 'Positive' if pred == 1 else 'Negative'
    conf   = round(proba * 100, 2) if result == 'Positive' else round((1 - proba) * 100, 2)
    risk   = get_risk_level(proba)
    insights = (
        f"Liver function — Total Bilirubin={total_bilirubin} mg/dL, "
        f"ALT={alamine_aminotransferase} IU/L, AST={aspartate_aminotransferase} IU/L, "
        f"Albumin={albumin} g/dL. Liver disease probability: {proba*100:.1f}%. Risk: {risk}."
    )
    return result, round(proba, 4), conf, risk, insights


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  LANGUAGE & THEME ROUTES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.route('/set_language/<lang>')
def set_language(lang):
    if lang in ('en', 'hi', 'mr'):
        session['lang'] = lang
    return redirect(request.referrer or url_for('home'))


@app.route('/toggle_dark_mode')
def toggle_dark_mode():
    session['dark_mode'] = not session.get('dark_mode', False)
    return redirect(request.referrer or url_for('home'))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  AUTH ROUTES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.route('/')
def home():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    role = session.get('role')
    if role == 'admin':   return redirect(url_for('admin_dashboard'))
    if role == 'doctor':  return redirect(url_for('doctor_dashboard'))
    return redirect(url_for('patient_dashboard'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('home'))
    if request.method == 'POST':
        email    = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        user = get_user_by_email(email)
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['name']    = user['name']
            session['email']   = user['email']
            session['role']    = user['role']
            log_action(email, 'Logged in')
            return redirect(url_for('home'))
        flash('Invalid username or password.', 'danger')
    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name           = request.form.get('name', '').strip()
        email          = request.form.get('email', '').strip()
        raw_password   = request.form.get('password', '')
        role           = request.form.get('role', 'patient')
        specialization = request.form.get('specialization') or None
        if role == 'admin':
            flash('Admin accounts cannot be created via registration.', 'danger')
            return render_template('register.html')
        if not name or not email or not raw_password:
            flash('All fields are required.', 'danger')
            return render_template('register.html')
        uid = create_user(name, email, generate_password_hash(raw_password), role, specialization)
        if uid:
            log_action(email, f'Registered as {role}')
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        else:
            flash('Email already registered.', 'danger')
    return render_template('register.html')


@app.route('/logout')
def logout():
    if 'email' in session:
        log_action(session['email'], 'Logged out')
    session.clear()
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('login'))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ADMIN ROUTES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.route('/admin_dashboard')
def admin_dashboard():
    if not _require_role('admin'):
        return redirect(url_for('login'))
    users       = [dict(u) for u in get_all_users()]
    logs        = [dict(l) for l in get_all_logs()]
    predictions = [dict(p) for p in get_all_predictions()]
    stats       = get_user_stats()
    analytics   = get_analytics_data()
    return render_template('dashboard_admin.html',
                           name=session['name'],
                           users=users, logs=logs,
                           predictions=predictions,
                           stats=stats, analytics=analytics)


@app.route('/delete_user/<int:user_id>')
def delete_user_route(user_id):
    if not _require_role('admin'):
        return redirect(url_for('login'))
    if user_id == session['user_id']:
        flash('You cannot delete your own account.', 'warning')
        return redirect(url_for('admin_dashboard'))
    user = get_user_by_id(user_id)
    if user:
        delete_user(user_id)
        log_action(session['email'], f"Deleted user {user['email']}")
        flash(f"User {user['email']} deleted.", 'success')
    else:
        flash('User not found.', 'danger')
    return redirect(url_for('admin_dashboard'))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ANALYTICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.route('/analytics')
def analytics_dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    analytics = get_analytics_data()
    stats     = get_user_stats()
    return render_template('analytics.html',
                           name=session['name'],
                           analytics=analytics,
                           stats=stats)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DOCTOR ROUTES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.route('/dashboard/doctor')
def doctor_dashboard():
    if not _require_role('doctor'):
        return redirect(url_for('login'))
    predictions = get_pending_reviews(session['user_id'])
    return render_template('dashboard_doctor.html',
                           name=session['name'],
                           predictions=predictions)


@app.route('/doctor/review/<int:prediction_id>')
def doctor_review_page(prediction_id):
    if not _require_role('doctor'):
        return redirect(url_for('login'))
    prediction = get_prediction_by_id(prediction_id)
    if not prediction:
        flash('Prediction not found.', 'danger')
        return redirect(url_for('doctor_dashboard'))
    patient         = get_user_by_id(prediction['patient_id'])
    parameters      = _safe_json(prediction['input_data'])
    existing_review = get_doctor_review(prediction_id)
    recs = _safe_json(prediction['recommendations']) if prediction['recommendations'] else {}
    return render_template('doctor_review.html',
                           prediction=prediction,
                           patient=patient,
                           parameters=parameters,
                           existing_review=existing_review,
                           recommendations=recs,
                           pdf_download_url=url_for('download_report', prediction_id=prediction_id),
                           name=session['name'])


@app.route('/doctor/submit_review/<int:prediction_id>', methods=['POST'])
def submit_doctor_review(prediction_id):
    if not _require_role('doctor'):
        return redirect(url_for('login'))
    prediction = get_prediction_by_id(prediction_id)
    if not prediction:
        flash('Prediction not found.', 'danger')
        return redirect(url_for('doctor_dashboard'))
    try:
        status         = request.form.get('status', '').strip()
        report         = request.form.get('report', '').strip()
        treatment_plan = request.form.get('treatment_plan', '').strip()
        followup_date  = request.form.get('followup_date') or None
        if not status or not report:
            flash('Status and report are required.', 'danger')
            return redirect(url_for('doctor_review_page', prediction_id=prediction_id))
        create_doctor_review(prediction_id, session['user_id'], session['name'],
                             status, report, treatment_plan, followup_date)
        patient = get_user_by_id(prediction['patient_id'])
        params  = _safe_json(prediction['input_data'])
        doctor_review_data = {
            'doctor_name':    session['name'],
            'specialization': 'General Physician',
            'review_date':    datetime.now().strftime('%B %d, %Y'),
            'status':         status,
            'report':         report,
            'treatment_plan': treatment_plan,
            'followup_date':  followup_date,
        }
        recs = _safe_json(prediction['recommendations']) if prediction['recommendations'] else None
        diag_data = _build_diagnosis_data(
            prediction, params, prediction['model_accuracy'] or 94.8,
            prediction['disease'], doctor_review=doctor_review_data, recommendations=recs
        )
        patient_data = _build_patient_data(patient)
        _generate_pdf_safe(prediction['id'], patient_data, diag_data)
        create_notification(prediction['patient_id'], 'review_completed',
                            'Doctor Review Completed',
                            f"Dr. {session['name']} reviewed your {prediction['disease']} report.",
                            prediction_id)
        log_report_action(prediction_id, 'reviewed', session['user_id'], session['email'],
                          f'Review status: {status}')
        flash('Review submitted! PDF updated.', 'success')
    except Exception as e:
        flash(f'Error: {e}', 'danger')
    return redirect(url_for('doctor_dashboard'))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PATIENT ROUTES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.route('/patient_dashboard')
@app.route('/dashboard/patient')
def patient_dashboard():
    if not _require_role('patient'):
        return redirect(url_for('login'))
    recent_tests = get_patient_predictions(session['email'])
    latest_bmi   = get_latest_bmi(session['user_id'])
    return render_template('dashboard_patient.html',
                           name=session['name'],
                           recent_tests=recent_tests,
                           latest_bmi=latest_bmi)


@app.route('/medical_history')
def medical_history():
    if not _require_role('patient'):
        return redirect(url_for('login'))
    all_preds = get_patient_predictions(session['email'])
    return render_template('medical_history.html',
                           name=session['name'],
                           predictions=all_preds)


@app.route('/delete_prediction/<int:prediction_id>', methods=['POST'])
def delete_prediction_route(prediction_id):
    if not _require_role('patient'):
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
    pred = get_prediction_by_id(prediction_id)
    if not pred:
        return jsonify({'success': False, 'error': 'Not found'}), 404
    if pred['patient_id'] != session['user_id']:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
    if pred['pdf_report_path'] and os.path.exists(pred['pdf_report_path']):
        try: os.remove(pred['pdf_report_path'])
        except: pass
    delete_prediction(prediction_id)
    return jsonify({'success': True})


@app.route('/bmi_calculator', methods=['GET', 'POST'])
def bmi_calculator():
    if not _require_role('patient'):
        return redirect(url_for('login'))
    result  = None
    history = get_user_bmi_history(session['user_id'])
    if request.method == 'POST':
        try:
            height_cm = float(request.form.get('height', 0))
            weight_kg = float(request.form.get('weight', 0))
            if height_cm <= 0 or weight_kg <= 0:
                flash('Please enter valid height and weight.', 'danger')
            else:
                bmi_val, bmi_cat = calculate_bmi(height_cm, weight_kg)
                save_bmi(session['user_id'], height_cm, weight_kg, bmi_val, bmi_cat)
                history = get_user_bmi_history(session['user_id'])
                result  = {'bmi': bmi_val, 'category': bmi_cat,
                           'height': height_cm, 'weight': weight_kg}
        except Exception as e:
            flash(f'Error: {e}', 'danger')
    return render_template('bmi_calculator.html',
                           name=session['name'],
                           result=result,
                           history=history)


@app.route('/diabetes_risk_calculator', methods=['GET', 'POST'])
def diabetes_risk_calculator():
    if not _require_role('patient'):
        return redirect(url_for('login'))
    result = None
    if request.method == 'POST':
        try:
            age            = int(request.form.get('age', 30))
            weight         = float(request.form.get('weight', 70))
            height_cm      = float(request.form.get('height', 170))
            family_history = request.form.get('family_history', 'no')
            smoking        = request.form.get('smoking', 'never')
            alcohol        = request.form.get('alcohol', 'none')
            exercise       = request.form.get('exercise', 'moderate')
            blood_pressure = request.form.get('blood_pressure', 'normal')
            result = calculate_diabetes_risk(
                age, weight, height_cm, family_history,
                smoking, alcohol, exercise, blood_pressure
            )
        except Exception as e:
            flash(f'Error: {e}', 'danger')
    return render_template('diabetes_risk_calculator.html',
                           name=session['name'],
                           result=result)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DIAGNOSIS ROUTES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.route('/diagnosis/diabetes')
def diabetes_diagnosis():
    if not _require_role('patient'): return redirect(url_for('login'))
    return render_template('diabetes_diagnosis.html', name=session['name'])


@app.route('/diagnosis/diabetes/predict', methods=['POST'])
def predict_diabetes():
    if not _require_role('patient'): return redirect(url_for('login'))
    if DM_MODEL is None:
        flash('Diabetes model is unavailable. Please run: python train_all.py', 'danger')
        return redirect(url_for('diabetes_diagnosis'))
    try:
        pregnancies       = float(request.form.get('pregnancies', 0))
        glucose           = float(request.form.get('glucose', 0))
        blood_pressure    = float(request.form.get('blood_pressure', 0))
        skin_thickness    = float(request.form.get('skin_thickness', 0))
        insulin           = float(request.form.get('insulin', 0))
        bmi               = float(request.form.get('bmi', 0))
        diabetes_pedigree = float(request.form.get('diabetes_pedigree', 0))
        age               = int(request.form.get('age', 0))

        result, proba, conf, risk, insights = predict_diabetes_ml(
            pregnancies, glucose, blood_pressure, skin_thickness,
            insulin, bmi, diabetes_pedigree, age
        )
        recs      = generate_recommendations('Diabetes', result, risk, bmi if bmi > 0 else None)
        recs_json = json.dumps(recs)
        input_data = json.dumps({
            'Pregnancies': pregnancies, 'Glucose': f'{glucose} mg/dL',
            'Blood Pressure': f'{blood_pressure} mm Hg', 'Skin Thickness': f'{skin_thickness} mm',
            'Insulin': f'{insulin} μU/mL', 'BMI': f'{bmi} kg/m²',
            'Diabetes Pedigree': diabetes_pedigree, 'Age': f'{age} years', 'Risk Level': risk,
        })
        pid = create_prediction(
            patient_id=session['user_id'], patient_username=session['name'],
            patient_email=session['email'], disease='Diabetes',
            prediction_result=result, probability=proba,
            input_data=input_data, ml_insights=insights, model_accuracy=75.97,
            confidence_score=conf, risk_level=risk, recommendations=recs_json,
            bmi_value=bmi if bmi > 0 else None
        )
        patient_data = _build_patient_data(get_user_by_id(session['user_id']), age=age)
        diag_data    = _build_diagnosis_data(
            get_prediction_by_id(pid), json.loads(input_data),
            75.97, 'Diabetes Type 2', risk_level=risk, recommendations=recs
        )
        _generate_pdf_safe(pid, patient_data, diag_data)
        log_action(session['email'], 'Diabetes prediction completed')
        log_report_action(pid, 'created', session['user_id'], session['email'],
                          f'Diabetes: {result} ({conf:.1f}%) | {risk}')
        create_notification(session['user_id'], 'report_generated', 'Diabetes Report Ready',
                            f'Result: {result} — {risk}', pid)
        flash(f'Diagnosis complete! Result: {result} — {risk}', 'success')
        return redirect(url_for('view_diagnosis_result', prediction_id=pid))
    except Exception as e:
        flash(f'Prediction error: {e}', 'danger')
        return redirect(url_for('diabetes_diagnosis'))


@app.route('/diagnosis/breast_cancer')
def breast_cancer_diagnosis():
    if not _require_role('patient'): return redirect(url_for('login'))
    return render_template('breast_cancer_diagnosis.html', name=session['name'])


@app.route('/diagnosis/breast_cancer/predict', methods=['POST'])
def predict_breast_cancer():
    if not _require_role('patient'): return redirect(url_for('login'))
    if BC_MODEL is None:
        flash('Breast Cancer model is unavailable. Please run: python train_all.py', 'danger')
        return redirect(url_for('breast_cancer_diagnosis'))
    try:
        radius_mean            = float(request.form.get('radius_mean', 0))
        texture_mean           = float(request.form.get('texture_mean', 0))
        perimeter_mean         = float(request.form.get('perimeter_mean', 0))
        area_mean              = float(request.form.get('area_mean', 0))
        smoothness_mean        = float(request.form.get('smoothness_mean', 0))
        compactness_mean       = float(request.form.get('compactness_mean', 0))
        concavity_mean         = float(request.form.get('concavity_mean', 0))
        concave_points_mean    = float(request.form.get('concave_points_mean', 0))
        symmetry_mean          = float(request.form.get('symmetry_mean', 0))
        fractal_dimension_mean = float(request.form.get('fractal_dimension_mean', 0))

        result, proba, conf, risk, insights = predict_breast_cancer_ml(
            radius_mean, texture_mean, perimeter_mean, area_mean,
            smoothness_mean, compactness_mean, concavity_mean,
            concave_points_mean, symmetry_mean, fractal_dimension_mean
        )
        recs      = generate_recommendations('Breast Cancer', result, risk)
        recs_json = json.dumps(recs)
        input_data = json.dumps({
            'Radius Mean': f'{radius_mean} μm', 'Texture Mean': str(texture_mean),
            'Perimeter Mean': f'{perimeter_mean} μm', 'Area Mean': f'{area_mean} μm²',
            'Smoothness Mean': str(smoothness_mean), 'Compactness Mean': str(compactness_mean),
            'Concavity Mean': str(concavity_mean), 'Concave Points Mean': str(concave_points_mean),
            'Symmetry Mean': str(symmetry_mean), 'Fractal Dimension Mean': str(fractal_dimension_mean),
        })
        pid = create_prediction(
            patient_id=session['user_id'], patient_username=session['name'],
            patient_email=session['email'], disease='Breast Cancer',
            prediction_result=result, probability=proba,
            input_data=input_data, ml_insights=insights, model_accuracy=92.98,
            confidence_score=conf, risk_level=risk, recommendations=recs_json
        )
        patient_data = _build_patient_data(get_user_by_id(session['user_id']), gender='Female')
        diag_data    = _build_diagnosis_data(
            get_prediction_by_id(pid), json.loads(input_data),
            92.98, 'Breast Cancer (WDBC)', risk_level=risk, recommendations=recs
        )
        _generate_pdf_safe(pid, patient_data, diag_data)
        log_action(session['email'], 'Breast Cancer prediction completed')
        log_report_action(pid, 'created', session['user_id'], session['email'],
                          f'Breast Cancer: {result} ({conf:.1f}%) | {risk}')
        create_notification(session['user_id'], 'report_generated', 'Breast Cancer Report Ready',
                            f'Result: {result}', pid)
        flash(f'Diagnosis complete! Result: {result} — {risk}', 'success')
        return redirect(url_for('view_diagnosis_result', prediction_id=pid))
    except Exception as e:
        flash(f'Prediction error: {e}', 'danger')
        return redirect(url_for('breast_cancer_diagnosis'))


@app.route('/diagnosis/liver_disease')
def liver_disease_diagnosis():
    if not _require_role('patient'): return redirect(url_for('login'))
    return render_template('liver_diagnosis.html', name=session['name'])


@app.route('/diagnosis/liver_disease/predict', methods=['POST'])
def predict_liver_disease():
    if not _require_role('patient'): return redirect(url_for('login'))
    if LV_MODEL is None:
        flash('Liver Disease model is unavailable. Please run: python train_all.py', 'danger')
        return redirect(url_for('liver_disease_diagnosis'))
    try:
        age                        = int(request.form.get('age', 0))
        gender                     = request.form.get('gender', 'Male')
        total_bilirubin            = float(request.form.get('total_bilirubin', 0))
        direct_bilirubin           = float(request.form.get('direct_bilirubin', 0))
        alkaline_phosphotase       = float(request.form.get('alkaline_phosphotase', 0))
        alamine_aminotransferase   = float(request.form.get('alamine_aminotransferase', 0))
        aspartate_aminotransferase = float(request.form.get('aspartate_aminotransferase', 0))
        total_protiens             = float(request.form.get('total_protiens', 0))
        albumin                    = float(request.form.get('albumin', 0))
        albumin_globulin_ratio     = float(request.form.get('albumin_globulin_ratio', 0))

        result, proba, conf, risk, insights = predict_liver_ml(
            age, gender, total_bilirubin, direct_bilirubin, alkaline_phosphotase,
            alamine_aminotransferase, aspartate_aminotransferase,
            total_protiens, albumin, albumin_globulin_ratio
        )
        recs      = generate_recommendations('Liver Disease', result, risk)
        recs_json = json.dumps(recs)
        input_data = json.dumps({
            'Age': f'{age} years', 'Gender': gender,
            'Total Bilirubin': f'{total_bilirubin} mg/dL',
            'Direct Bilirubin': f'{direct_bilirubin} mg/dL',
            'Alkaline Phosphatase': f'{alkaline_phosphotase} IU/L',
            'ALT': f'{alamine_aminotransferase} IU/L',
            'AST': f'{aspartate_aminotransferase} IU/L',
            'Total Proteins': f'{total_protiens} g/dL',
            'Albumin': f'{albumin} g/dL',
            'A/G Ratio': str(albumin_globulin_ratio),
        })
        pid = create_prediction(
            patient_id=session['user_id'], patient_username=session['name'],
            patient_email=session['email'], disease='Liver Disease',
            prediction_result=result, probability=proba,
            input_data=input_data, ml_insights=insights, model_accuracy=73.50,
            confidence_score=conf, risk_level=risk, recommendations=recs_json
        )
        patient_data = _build_patient_data(get_user_by_id(session['user_id']), age=age, gender=gender)
        diag_data    = _build_diagnosis_data(
            get_prediction_by_id(pid), json.loads(input_data),
            73.50, 'Liver Disease (ILPD)', risk_level=risk, recommendations=recs
        )
        _generate_pdf_safe(pid, patient_data, diag_data)
        log_action(session['email'], 'Liver Disease prediction completed')
        log_report_action(pid, 'created', session['user_id'], session['email'],
                          f'Liver: {result} ({conf:.1f}%) | {risk}')
        create_notification(session['user_id'], 'report_generated', 'Liver Disease Report Ready',
                            f'Result: {result}', pid)
        flash(f'Diagnosis complete! Result: {result} — {risk}', 'success')
        return redirect(url_for('view_diagnosis_result', prediction_id=pid))
    except Exception as e:
        flash(f'Prediction error: {e}', 'danger')
        return redirect(url_for('liver_disease_diagnosis'))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  RESULT & REPORT ROUTES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.route('/diagnosis/result/<int:prediction_id>')
def view_diagnosis_result(prediction_id):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    prediction = get_prediction_by_id(prediction_id)
    if not prediction:
        flash('Prediction not found.', 'danger')
        return redirect(url_for('patient_dashboard'))
    if session['role'] == 'patient' and prediction['patient_id'] != session['user_id']:
        flash('Unauthorized.', 'danger')
        return redirect(url_for('patient_dashboard'))
    parameters      = _safe_json(prediction['input_data'])
    recommendations = _safe_json(prediction['recommendations']) if prediction['recommendations'] else {}
    prob    = prediction['probability'] or 0
    pos_pct = round(prob * 100, 1)
    neg_pct = round((1 - prob) * 100, 1)
    return render_template('diagnosis_results.html',
                           prediction=prediction,
                           parameters=parameters,
                           recommendations=recommendations,
                           pos_pct=pos_pct, neg_pct=neg_pct,
                           name=session['name'])


@app.route('/download_report/<int:prediction_id>')
def download_report(prediction_id):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    prediction = get_prediction_by_id(prediction_id)
    if not prediction:
        flash('Prediction not found.', 'danger')
        return redirect(url_for('patient_dashboard'))
    if session['role'] == 'patient' and prediction['patient_id'] != session['user_id']:
        flash('Unauthorized.', 'danger')
        return redirect(url_for('patient_dashboard'))
    pdf_path = prediction['pdf_report_path']
    if not pdf_path or not os.path.exists(pdf_path):
        patient = get_user_by_id(prediction['patient_id'])
        params  = _safe_json(prediction['input_data'])
        dr      = get_doctor_review(prediction_id)
        doctor_review_data = None
        if dr:
            doctor_review_data = {
                'doctor_name': dr['doctor_name'], 'specialization': 'General Physician',
                'review_date': dr['reviewed_at'], 'status': dr['review_status'],
                'report': dr['medical_report'], 'treatment_plan': dr['treatment_plan'],
                'followup_date': dr['followup_date'],
            }
        recs      = _safe_json(prediction['recommendations']) if prediction['recommendations'] else None
        diag_data = _build_diagnosis_data(
            prediction, params, prediction['model_accuracy'] or 94.8,
            prediction['disease'], doctor_review=doctor_review_data, recommendations=recs
        )
        patient_data = _build_patient_data(patient)
        pdf_path = generate_and_save_report(prediction['id'], patient_data, diag_data)
        update_prediction_pdf_path(prediction['id'], pdf_path)
    log_report_action(prediction_id, 'downloaded', session['user_id'], session['email'], 'PDF downloaded')
    return send_file(pdf_path, mimetype='application/pdf', as_attachment=True,
                     download_name=f"diagnosis_report_{prediction['id']}.pdf")


@app.route('/doctor_feedback/<int:prediction_id>')
def view_doctor_feedback(prediction_id):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    prediction = get_prediction_by_id(prediction_id)
    if not prediction:
        flash('Prediction not found.', 'danger')
        return redirect(url_for('patient_dashboard'))
    if session['role'] == 'patient' and prediction['patient_id'] != session['user_id']:
        flash('Unauthorized.', 'danger')
        return redirect(url_for('patient_dashboard'))
    doctor_review = get_doctor_review(prediction_id)
    if not doctor_review:
        flash('Doctor review not yet available.', 'warning')
        return redirect(url_for('view_diagnosis_result', prediction_id=prediction_id))
    parameters = _safe_json(prediction['input_data'])
    recs = _safe_json(prediction['recommendations']) if prediction['recommendations'] else {}
    return render_template('doctor_feedback.html',
                           prediction=prediction,
                           doctor_review=doctor_review,
                           parameters=parameters,
                           recommendations=recs,
                           name=session['name'])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  API ROUTES
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@app.route('/get_doctors')
def get_doctors():
    if 'user_id' not in session:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
    try:
        doctors = get_all_doctors()
        return jsonify({'success': True, 'doctors': [
            {'id': d['id'], 'name': d['name'], 'email': d['email'],
             'specialization': d['specialization'] or 'General Physician'}
            for d in doctors
        ]})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/send_to_doctor/<int:prediction_id>', methods=['POST'])
def send_to_doctor_route(prediction_id):
    if 'user_id' not in session:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
    prediction = get_prediction_by_id(prediction_id)
    if not prediction:
        return jsonify({'success': False, 'error': 'Prediction not found'}), 404
    if prediction['patient_id'] != session['user_id']:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 403
    try:
        data               = request.get_json() or {}
        specific_doctor_id = data.get('doctor_id')
        if not specific_doctor_id:
            return jsonify({'success': False, 'error': 'Please select a doctor'}), 400
        doctors = get_all_doctors()
        target  = [d for d in doctors if d['id'] == int(specific_doctor_id)]
        if not target:
            return jsonify({'success': False, 'error': 'Doctor not found'}), 404
        doctor = target[0]
        assign_doctor_to_prediction(prediction_id, doctor['id'])
        update_prediction_status(prediction_id, 'Sent to Doctor')
        create_notification(doctor['id'], 'new_review_request', 'New Report for Review',
                            f"New {prediction['disease']} report from {session['name']} needs review.",
                            prediction_id)
        log_report_action(prediction_id, 'sent_to_doctor', session['user_id'], session['email'],
                          f"Sent to Dr. {doctor['name']}")
        return jsonify({'success': True, 'message': f"Report sent to Dr. {doctor['name']}!"})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/analytics')
def api_analytics():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 403
    return jsonify(get_analytics_data())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ENTRY POINT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
