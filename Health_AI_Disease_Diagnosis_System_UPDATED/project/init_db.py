"""
Health AI — Setup Script
Run this ONCE before starting the app:
    python init_db.py
"""
import os, sys

BASE = os.path.dirname(os.path.abspath(__file__))

def check_models():
    """Check if ML models exist, retrain if missing."""
    missing = []
    for disease in ['diabetes', 'breast_cancer', 'liver']:
        mp = os.path.join(BASE, 'model', disease, 'model.pkl')
        if not os.path.exists(mp):
            missing.append(disease)
    if missing:
        print(f'[SETUP] Models missing for: {missing}')
        print('[SETUP] Retraining models...')
        import train_all
        # Call each training function
        if 'diabetes' in missing:
            try: train_all.train_diabetes()
            except Exception as e: print(f'  diabetes failed: {e}')
        if 'breast_cancer' in missing:
            try: train_all.train_breast_cancer()
            except Exception as e: print(f'  breast_cancer failed: {e}')
        if 'liver' in missing:
            try: train_all.train_liver()
            except Exception as e: print(f'  liver failed: {e}')
    else:
        print('[SETUP] All ML models found ✅')

if __name__ == '__main__':
    print('\n🏥 Health AI — Initializing...\n')
    
    # Step 1: Check models
    check_models()
    
    # Step 2: Database
    from database import init_db, repair_db
    init_db()
    repair_db()
    
    print('\n✅ Setup complete!')
    print('   Run: python app.py')
    print('   Open: http://localhost:5000')
    print('   Login: admin / admin123\n')
