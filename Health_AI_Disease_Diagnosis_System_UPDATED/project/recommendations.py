"""
Health Recommendation Engine
Generates personalized recommendations based on disease, prediction result, and risk level.
"""


RECOMMENDATIONS = {
    'Diabetes': {
        'Positive': {
            'High Risk': {
                'diet': ['Leafy greens (spinach, kale)', 'Non-starchy vegetables', 'Whole grains (oats, quinoa)', 'Lean protein (chicken, fish)', 'Nuts and seeds', 'Berries (low glycemic)'],
                'avoid': ['White rice and white bread', 'Sugary drinks (soda, juice)', 'Processed snacks and sweets', 'Fried foods', 'Full-fat dairy', 'Alcohol'],
                'exercise': ['30–45 min brisk walking daily', 'Resistance training 3x/week', 'Swimming or cycling', 'Yoga for stress management', 'Avoid prolonged sitting'],
                'water': '2.5–3 liters per day',
                'sleep': '7–8 hours; poor sleep worsens blood sugar control',
                'doctor': 'Consult an endocrinologist immediately. Regular HbA1c testing every 3 months. Monitor blood glucose daily.',
                'lifestyle': ['Quit smoking — it worsens insulin resistance', 'Manage stress with meditation', 'Monitor feet daily', 'Keep a food diary', 'Take medications as prescribed'],
            },
            'Moderate Risk': {
                'diet': ['High-fiber vegetables', 'Legumes (lentils, beans)', 'Whole grains in moderation', 'Lean meats and fish', 'Low-fat dairy', 'Fresh fruits (limit portions)'],
                'avoid': ['Refined sugar', 'White flour products', 'Packaged/processed foods', 'High-sodium foods', 'Sweet beverages'],
                'exercise': ['30 min moderate exercise 5 days/week', 'Strength training 2x/week', 'Yoga or Pilates', 'Evening walks after meals'],
                'water': '2–2.5 liters per day',
                'sleep': '7–8 hours with consistent schedule',
                'doctor': 'Consult a doctor for diabetes management plan. HbA1c test every 6 months. Consider a diabetes educator.',
                'lifestyle': ['Reduce stress levels', 'Track carbohydrate intake', 'Check blood pressure regularly', 'Maintain healthy weight'],
            },
            'Low Risk': {
                'diet': ['Balanced diet with all food groups', 'More fiber-rich foods', 'Lean proteins', 'Healthy fats (avocado, olive oil)'],
                'avoid': ['Excessive sugar', 'Refined carbohydrates', 'Late-night eating'],
                'exercise': ['150 min moderate exercise per week', 'Daily walks', 'Active lifestyle choices'],
                'water': '2 liters per day',
                'sleep': '7–8 hours nightly',
                'doctor': 'Annual diabetes check-up. Discuss family history with your doctor.',
                'lifestyle': ['Maintain healthy BMI', 'Annual health screening', 'Reduce processed food intake'],
            },
        },
        'Negative': {
            'Low Risk': {
                'diet': ['Continue balanced nutrition', 'Plenty of vegetables and fruits', 'Whole grains', 'Lean proteins'],
                'avoid': ['Excessive sugar and sweets', 'Highly processed foods'],
                'exercise': ['At least 150 min of activity per week', 'Mix of cardio and strength'],
                'water': '2 liters per day',
                'sleep': '7–9 hours per night',
                'doctor': 'Annual health check-up recommended. Screen for diabetes every 3 years if risk factors present.',
                'lifestyle': ['Maintain current healthy habits', 'Annual blood sugar screening', 'Stay physically active'],
            },
        },
    },

    'Breast Cancer': {
        'Malignant': {
            'High Risk': {
                'diet': ['Anti-inflammatory foods (turmeric, ginger)', 'Cruciferous vegetables (broccoli, cauliflower)', 'Berries high in antioxidants', 'Omega-3 rich fish (salmon, sardines)', 'Green tea', 'Flaxseeds'],
                'avoid': ['Processed meats', 'Alcohol completely', 'High-fat processed foods', 'Excess red meat', 'Refined sugars'],
                'exercise': ['Gentle walking 20–30 min daily (as tolerated)', 'Yoga and gentle stretching', 'Consult oncologist before intense exercise', 'Light resistance training when cleared'],
                'water': '2.5–3 liters per day to support treatment',
                'sleep': '8–9 hours; rest is crucial during treatment',
                'doctor': 'Seek oncologist consultation IMMEDIATELY. Discuss treatment options (surgery, radiation, chemotherapy). Get a second opinion.',
                'lifestyle': ['Avoid all alcohol', 'Reduce stress with support groups', 'Keep all medical appointments', 'Inform family members to get screened', 'Join a cancer support group'],
            },
            'Moderate Risk': {
                'diet': ['Plant-based diet emphasis', 'Antioxidant-rich foods', 'Low-fat dairy options', 'Fish and lean poultry', 'Colorful fruits and vegetables'],
                'avoid': ['Alcohol', 'Hormone-disrupting chemicals in food packaging', 'Processed meats', 'High-fat diets'],
                'exercise': ['30 min moderate activity 5 days/week', 'Yoga for wellbeing', 'Swimming'],
                'water': '2–2.5 liters per day',
                'sleep': '7–9 hours; prioritize rest',
                'doctor': 'Urgent specialist referral needed. Biopsy and imaging required. Discuss treatment planning.',
                'lifestyle': ['Stop smoking immediately', 'Limit alcohol', 'Practice stress-reduction techniques', 'Monthly self-examinations'],
            },
        },
        'Benign': {
            'Low Risk': {
                'diet': ['Mediterranean diet', 'Plenty of fruits and vegetables', 'Whole grains', 'Healthy fats', 'Limit red meat'],
                'avoid': ['Excessive alcohol', 'Processed meats', 'High-fat junk food'],
                'exercise': ['Regular aerobic exercise', '150 min/week minimum', 'Strength training 2x/week'],
                'water': '2 liters per day',
                'sleep': '7–8 hours per night',
                'doctor': 'Continue regular mammogram screening (annually after 40). Monthly self-examination. Annual clinical breast exam.',
                'lifestyle': ['Monthly breast self-exams', 'Maintain healthy weight', 'Limit alcohol consumption', 'Know your family history'],
            },
        },
    },

    'Liver Disease': {
        'Positive': {
            'High Risk': {
                'diet': ['High-protein foods (eggs, lean meat)', 'Vegetables (beets, carrots, leafy greens)', 'Garlic and grapefruit', 'Olive oil', 'Green tea', 'Nuts (walnuts)'],
                'avoid': ['Alcohol COMPLETELY', 'High-fat foods', 'Fried foods', 'Excess red meat', 'Salt/sodium', 'Raw shellfish', 'Supplements without doctor approval'],
                'exercise': ['Light walking 15–20 min daily', 'Gentle yoga', 'No strenuous exercise until cleared', 'Monitor fatigue levels'],
                'water': '2–2.5 liters per day (unless fluid restriction advised)',
                'sleep': '8+ hours; the liver repairs during sleep',
                'doctor': 'Urgent hepatologist consultation. Liver function tests, ultrasound. Assess for cirrhosis or hepatitis. Medication review immediately.',
                'lifestyle': ['Zero alcohol — critical', 'Avoid all unnecessary medications/supplements', 'Vaccinate for hepatitis A and B', 'Avoid toxin exposure', 'Never skip follow-ups'],
            },
            'Moderate Risk': {
                'diet': ['Balanced protein intake', 'Liver-supportive foods (beets, leafy greens)', 'Anti-inflammatory diet', 'Complex carbohydrates', 'Low-fat foods'],
                'avoid': ['All alcohol', 'High-fat fried foods', 'Excess sodium', 'Processed foods', 'Energy drinks'],
                'exercise': ['30 min light to moderate exercise', 'Walking and swimming', 'No heavy weight training'],
                'water': '2 liters per day',
                'sleep': '7–9 hours to aid liver repair',
                'doctor': 'Hepatologist referral recommended. Regular liver function tests. Ultrasound evaluation.',
                'lifestyle': ['Abstain from alcohol', 'Review all medications with doctor', 'Maintain healthy BMI', 'Manage diabetes and cholesterol'],
            },
        },
        'Negative': {
            'Low Risk': {
                'diet': ['Liver-healthy foods: coffee (in moderation), leafy greens, nuts', 'Low-fat diet', 'Lean proteins', 'Plenty of water'],
                'avoid': ['Excessive alcohol', 'High-fat and fried foods', 'Excess medications'],
                'exercise': ['Regular moderate exercise', '30 min daily walking'],
                'water': '2 liters per day',
                'sleep': '7–8 hours per night',
                'doctor': 'Annual liver function test especially if you drink alcohol or use medications. Hepatitis screening.',
                'lifestyle': ['Moderate alcohol only', 'Maintain healthy weight', 'Annual health checks', 'Careful medication use'],
            },
        },
    },
}


def get_risk_level(probability: float, disease: str = None) -> str:
    """Classify risk level based on probability."""
    pct = probability * 100
    if pct >= 70:
        return 'High Risk'
    elif pct >= 40:
        return 'Moderate Risk'
    else:
        return 'Low Risk'


def get_risk_color(risk_level: str) -> str:
    mapping = {
        'High Risk':     '#dc2626',
        'Moderate Risk': '#d97706',
        'Low Risk':      '#059669',
    }
    return mapping.get(risk_level, '#64748b')


def get_risk_badge_class(risk_level: str) -> str:
    mapping = {
        'High Risk':     'risk-high',
        'Moderate Risk': 'risk-moderate',
        'Low Risk':      'risk-low',
    }
    return mapping.get(risk_level, 'risk-low')


def generate_recommendations(disease: str, prediction_result: str, risk_level: str, bmi: float = None) -> dict:
    """
    Generate personalized health recommendations.
    Returns a dict with keys: diet, avoid, exercise, water, sleep, doctor, lifestyle
    """
    disease_recs = RECOMMENDATIONS.get(disease, {})
    result_recs  = disease_recs.get(prediction_result, {})

    # Try exact risk level, fallback to closest
    recs = result_recs.get(risk_level)
    if recs is None:
        # Fallback order
        for fallback in ['Low Risk', 'Moderate Risk', 'High Risk']:
            recs = result_recs.get(fallback)
            if recs:
                break

    if recs is None:
        # Generic fallback
        recs = {
            'diet': ['Balanced diet with fruits, vegetables, whole grains, lean proteins'],
            'avoid': ['Processed foods', 'Excessive sugar', 'Alcohol'],
            'exercise': ['30 minutes of moderate exercise daily', '150 minutes per week minimum'],
            'water': '2 liters per day',
            'sleep': '7–8 hours per night',
            'doctor': 'Consult your healthcare provider for personalized advice.',
            'lifestyle': ['Maintain healthy lifestyle', 'Regular health check-ups', 'Manage stress'],
        }

    # Add BMI-specific advice if available
    if bmi is not None:
        if bmi >= 30:
            recs = dict(recs)
            recs['lifestyle'] = list(recs.get('lifestyle', [])) + [
                f'Current BMI: {bmi:.1f} (Obese) — Weight loss recommended',
                'Aim to lose 5–10% body weight to improve health outcomes',
                'Consider referral to a nutritionist',
            ]
        elif bmi >= 25:
            recs = dict(recs)
            recs['lifestyle'] = list(recs.get('lifestyle', [])) + [
                f'Current BMI: {bmi:.1f} (Overweight) — Gradual weight loss advised',
            ]

    return recs


def calculate_bmi(height_cm: float, weight_kg: float) -> tuple:
    """Returns (bmi_value, bmi_category)"""
    if height_cm <= 0 or weight_kg <= 0:
        return None, None
    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)
    bmi = round(bmi, 1)

    if bmi < 18.5:
        category = 'Underweight'
    elif bmi < 25:
        category = 'Normal'
    elif bmi < 30:
        category = 'Overweight'
    else:
        category = 'Obese'

    return bmi, category


def calculate_diabetes_risk(age, weight, height_cm, family_history,
                             smoking, alcohol, exercise, blood_pressure) -> dict:
    """
    Rule-based diabetes risk calculator (independent of ML model).
    Returns dict with risk_score, risk_percentage, risk_level, suggestions
    """
    score = 0

    # Age scoring
    if age >= 65:    score += 4
    elif age >= 45:  score += 3
    elif age >= 35:  score += 2
    elif age >= 25:  score += 1

    # BMI scoring
    if height_cm > 0 and weight > 0:
        bmi, _ = calculate_bmi(height_cm, weight)
        if bmi is not None:
            if bmi >= 35:    score += 5
            elif bmi >= 30:  score += 4
            elif bmi >= 27:  score += 3
            elif bmi >= 25:  score += 2

    # Family history
    if family_history == 'yes': score += 4

    # Smoking
    if smoking == 'current':   score += 3
    elif smoking == 'former':  score += 1

    # Alcohol
    if alcohol == 'heavy':     score += 2
    elif alcohol == 'moderate': score += 1

    # Exercise (inverse)
    if exercise == 'none':      score += 3
    elif exercise == 'light':   score += 2
    elif exercise == 'moderate': score += 1

    # Blood pressure
    if blood_pressure == 'high':     score += 3
    elif blood_pressure == 'border': score += 2

    max_score = 24
    risk_pct  = min(round((score / max_score) * 100, 1), 100)

    if risk_pct >= 60:
        risk_level = 'High Risk'
    elif risk_pct >= 35:
        risk_level = 'Moderate Risk'
    else:
        risk_level = 'Low Risk'

    suggestions = []
    if blood_pressure in ('high', 'border'):
        suggestions.append('Control blood pressure through diet and medication if prescribed')
    if family_history == 'yes':
        suggestions.append('Given family history, get screened for diabetes annually')
    if smoking == 'current':
        suggestions.append('Quit smoking — significantly reduces diabetes risk')
    if exercise in ('none', 'light'):
        suggestions.append('Increase physical activity to at least 150 min/week')
    if alcohol == 'heavy':
        suggestions.append('Reduce alcohol consumption significantly')

    bmi_val, bmi_cat = calculate_bmi(height_cm, weight) if height_cm > 0 else (None, None)
    if bmi_val and bmi_val >= 25:
        suggestions.append(f'Work on weight management (BMI: {bmi_val} — {bmi_cat})')

    if not suggestions:
        suggestions.append('Maintain current healthy lifestyle')
        suggestions.append('Annual health check-up recommended')

    return {
        'score':          score,
        'max_score':      max_score,
        'risk_percentage': risk_pct,
        'risk_level':     risk_level,
        'suggestions':    suggestions,
        'bmi':            bmi_val,
        'bmi_category':   bmi_cat,
    }
