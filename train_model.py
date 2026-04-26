import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

def train_dummy_model():
    print("🚀 Generating synthetic PaySim data for dummy model training...")
    
    # Create models directory if it doesn't exist
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    # Generate synthetic data matching the 13 features expected in api/main.py
    # 1. amount
    # 2. log1p(amount)
    # 3. amount / 10000
    # 4. balance_diff_orig
    # 5. balance_diff_dest
    # 6. is_balance_match
    # 7. type_encoded
    # 8. time_since_last_txn
    # 9. transaction_count_10min
    # 10. is_dormant
    # 11. is_large_txn
    # 12. is_new_receiver
    # 13. has_balance_error
    
    n_samples = 1000
    np.random.seed(42)
    
    # Random features
    X = np.random.rand(n_samples, 13)
    # Simple rule for fraud: if amount is very large (feature 0) or balance error (feature 12)
    y = ((X[:, 0] > 0.8) | (X[:, 12] > 0.8)).astype(int)
    
    # Define feature names for reference
    feature_names = [
        'amount', 'amount_log', 'amount_scaled', 'balance_diff_orig', 
        'balance_diff_dest', 'is_balance_match', 'type_encoded', 
        'time_since_last_txn', 'transaction_count_10min', 'is_dormant', 
        'is_large_txn', 'is_new_receiver', 'has_balance_error'
    ]
    
    print(f"📊 Training XGBoost model with {n_samples} samples...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    model = XGBClassifier(n_estimators=10, max_depth=3, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Save files
    print(f"💾 Saving model components to {models_dir}...")
    joblib.dump(model, models_dir / "fraud_model.pkl")
    joblib.dump(scaler, models_dir / "scaler.pkl")
    joblib.dump(feature_names, models_dir / "feature_columns.pkl")
    
    print("✅ Dummy model training complete!")

if __name__ == "__main__":
    train_dummy_model()
