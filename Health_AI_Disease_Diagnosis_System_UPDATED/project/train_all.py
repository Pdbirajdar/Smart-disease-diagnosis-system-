"""
=============================================================
  MASTER TRAINING SCRIPT — Run this to train/retrain models
  Usage: python train_all.py
=============================================================
"""
import os, sys, warnings
warnings.filterwarnings('ignore')

BASE   = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, 'models')
MODEL  = os.path.join(BASE, 'model')

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ── Helpers ──────────────────────────────────────────────────────────────────
def save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)

def banner(msg):
    print(f'\n{"="*55}')
    print(f'  {msg}')
    print(f'{"="*55}')

# ═══════════════════════════════════════════════════════════
#  1. DIABETES
# ═══════════════════════════════════════════════════════════
def train_diabetes():
    banner('TRAINING: Diabetes Model')
    df = pd.read_csv(os.path.join(MODELS, 'diabetes dataset', 'diabetes.csv'))
    print(f'Dataset: {df.shape}')

    # Clean zeros that should be NaN
    for col in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].median())

    # Feature engineering
    df['BMI_Age']          = df['BMI'] * df['Age']
    df['Glucose_BMI']      = df['Glucose'] * df['BMI']
    df['Glucose_Age']      = df['Glucose'] * df['Age']
    df['Glucose_Squared']  = df['Glucose'] ** 2
    df['BMI_Squared']      = df['BMI'] ** 2
    df['Age_Category']     = pd.cut(df['Age'],     bins=[0,30,45,60,200], labels=[0,1,2,3]).astype(int)
    df['BMI_Category']     = pd.cut(df['BMI'],     bins=[0,18.5,25,30,200], labels=[0,1,2,3]).astype(int)
    df['Glucose_Category'] = pd.cut(df['Glucose'], bins=[0,100,125,200,400], labels=[0,1,2,3]).astype(int)

    FEATURES = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI',
                'DiabetesPedigreeFunction','Age','BMI_Age','Glucose_BMI','Glucose_Age',
                'Glucose_Squared','BMI_Squared','Age_Category','BMI_Category','Glucose_Category']

    X = df[FEATURES].values
    y = df['Outcome'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42,
                                   min_samples_split=5, min_samples_leaf=2,
                                   class_weight='balanced')
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f'Accuracy: {acc*100:.2f}%')

    out = os.path.join(MODEL, 'diabetes')
    save(model,  os.path.join(out, 'model.pkl'))
    save(scaler, os.path.join(out, 'scaler.pkl'))
    save(FEATURES, os.path.join(out, 'feature_names.pkl'))
    print('Saved to model/diabetes/')
    return acc

# ═══════════════════════════════════════════════════════════
#  2. BREAST CANCER
# ═══════════════════════════════════════════════════════════
def train_breast_cancer():
    banner('TRAINING: Breast Cancer Model')
    df = pd.read_csv(os.path.join(MODELS, 'Breast_cancer dataset', 'data.csv'))
    print(f'Dataset: {df.shape}')

    # Drop unused cols
    df = df.drop(columns=[c for c in ['id','Unnamed: 32'] if c in df.columns], errors='ignore')
    df['diagnosis'] = (df['diagnosis'] == 'M').astype(int)

    FEATURES = ['radius_mean','texture_mean','perimeter_mean','area_mean','smoothness_mean',
                'compactness_mean','concavity_mean','concave points_mean','symmetry_mean',
                'fractal_dimension_mean']

    # Rename if needed
    rename_map = {'concave points_mean': 'concave_points_mean'}
    df = df.rename(columns=rename_map)
    FEATURES = [rename_map.get(f, f) for f in FEATURES]

    X = df[FEATURES].values
    y = df['diagnosis'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42,
                                   min_samples_split=3, class_weight='balanced')
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f'Accuracy: {acc*100:.2f}%')

    out = os.path.join(MODEL, 'breast_cancer')
    save(model,  os.path.join(out, 'model.pkl'))
    save(scaler, os.path.join(out, 'scaler.pkl'))
    save(FEATURES, os.path.join(out, 'feature_names.pkl'))
    print('Saved to model/breast_cancer/')
    return acc

# ═══════════════════════════════════════════════════════════
#  3. LIVER DISEASE
# ═══════════════════════════════════════════════════════════
def train_liver():
    banner('TRAINING: Liver Disease Model')
    df = pd.read_csv(os.path.join(MODELS, 'liver dataset', 'indian_liver_patient.csv'))
    print(f'Dataset: {df.shape}')

    # Encode gender
    df['Gender'] = (df['Gender'] == 'Male').astype(int)

    # Fill missing
    df = df.fillna(df.median(numeric_only=True))

    # Target column — last column or 'Dataset'
    target = 'Dataset' if 'Dataset' in df.columns else df.columns[-1]
    df[target] = (df[target] == 1).astype(int)

    FEATURES = ['Age','Gender','Total_Bilirubin','Direct_Bilirubin',
                'Alkaline_Phosphotase','Alamine_Aminotransferase',
                'Aspartate_Aminotransferase','Total_Protiens',
                'Albumin','Albumin_and_Globulin_Ratio']
    # Keep only existing cols
    FEATURES = [f for f in FEATURES if f in df.columns]

    X = df[FEATURES].values
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42,
                                   class_weight='balanced')
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f'Accuracy: {acc*100:.2f}%')

    out = os.path.join(MODEL, 'liver')
    save(model,  os.path.join(out, 'model.pkl'))
    save(scaler, os.path.join(out, 'scaler.pkl'))
    save(FEATURES, os.path.join(out, 'feature_names.pkl'))
    print('Saved to model/liver/')
    return acc

# ═══════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('\n🏥 Health AI — Training All Models\n')
    results = {}
    try:
        results['Diabetes']      = train_diabetes()
    except Exception as e:
        print(f'Diabetes training FAILED: {e}')

    try:
        results['Breast Cancer'] = train_breast_cancer()
    except Exception as e:
        print(f'Breast Cancer training FAILED: {e}')

    try:
        results['Liver Disease'] = train_liver()
    except Exception as e:
        print(f'Liver training FAILED: {e}')

    banner('TRAINING COMPLETE')
    for name, acc in results.items():
        print(f'  {name}: {acc*100:.2f}%')
    print('\n✅ Run: python app.py')
