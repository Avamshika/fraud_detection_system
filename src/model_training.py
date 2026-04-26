import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix)
import mlflow
import mlflow.xgboost
import joblib
import numpy as np
import pandas as pd
from data_loader import PaySimDataLoader

class PaySimFraudTrainer:
    """Trains fraud detection model on PaySim data with probability outputs"""
    
    def __init__(self):
        self.model = None
        self.calibrated_model = None
        
    def train_xgboost(self, X_train, y_train, X_test, y_test):
        """Train XGBoost model that outputs PROBABILITIES like 0.567"""
        
        print("\n🚀 Training XGBoost on PaySim mobile money data...")
        
        # Calculate class weights for imbalance
        scale_pos_weight = len(y_train[y_train==0]) / len(y_train[y_train==1])
        print(f"   Class imbalance ratio: {scale_pos_weight:.2f}")
        
        # XGBoost model - naturally outputs probabilities
        model = xgb.XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss',
            random_state=42,
            use_label_encoder=False
        )
        
        # Train with early stopping
        eval_set = [(X_train, y_train), (X_test, y_test)]
        model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False,
            early_stopping_rounds=20
        )
        
        # Get PROBABILITIES (not just 0/1!)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        print(f"\n📈 Model Performance on PaySim Data:")
        for metric, value in metrics.items():
            print(f"   {metric.upper()}: {value:.4f}")
        
        # Show probability distribution
        print(f"\n🎯 Probability outputs (examples):")
        print(f"   {y_pred_proba[:10]}")  # Shows like [0.002, 0.567, 0.891, ...]
        print(f"   Range: [{y_pred_proba.min():.4f}, {y_pred_proba.max():.4f}]")
        
        # Log with MLflow
        mlflow.set_experiment("PaySim_Fraud_Detection")
        with mlflow.start_run():
            mlflow.log_params(model.get_params())
            for metric, value in metrics.items():
                mlflow.log_metric(metric, value)
            mlflow.xgboost.log_model(model, "paysim_fraud_model")
        
        self.model = model
        
        # Calibrate for better probability accuracy
        self.calibrate_probabilities(X_train, y_train)
        
        return model, metrics
    
    def calibrate_probabilities(self, X_train, y_train):
        """Calibrate model to output accurate probabilities (not extreme values)"""
        print("\n🔧 Calibrating probabilities for accurate risk scoring...")
        
        self.calibrated_model = CalibratedClassifierCV(
            self.model, 
            method='sigmoid',  # Platt scaling
            cv=3
        )
        self.calibrated_model.fit(X_train, y_train)
        
        # Test calibration
        test_probs = self.calibrated_model.predict_proba(X_train[:1000])[:, 1]
        print(f"   Calibrated probability range: [{test_probs.min():.4f}, {test_probs.max():.4f}]")
        print(f"   Sample calibrated outputs: {test_probs[:5]}")
        
        return self.calibrated_model
    
    def predict_probability(self, features):
        """Get REAL probability score (returns like 0.5673)"""
        if self.calibrated_model is None:
            raise ValueError("Model not trained!")
        
        proba = self.calibrated_model.predict_proba(features)[0][1]
        return round(proba, 4)
    
    def predict_batch(self, features):
        """Get probabilities for multiple transactions"""
        if self.calibrated_model is None:
            raise ValueError("Model not trained!")
        
        probas = self.calibrated_model.predict_proba(features)[:, 1]
        return np.round(probas, 4)
    
    def save_model(self, path='models/paysim_fraud_model.pkl'):
        """Save trained model"""
        joblib.dump(self.calibrated_model, path)
        print(f"✅ Model saved to {path}")
    
    def get_feature_importance(self, feature_names):
        """Get feature importance for explanations"""
        importance = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n📊 Top 10 Features for Fraud Detection:")
        print(importance.head(10))
        return importance

# Train the model
if __name__ == "__main__":
    print("="*60)
    print("PAYSIM FRAUD DETECTION SYSTEM - TRAINING")
    print("="*60)
    
    # Load data
    loader = PaySimDataLoader()
    loader.load_data(sample_size=200000)  # Use 200k transactions
    
    # Prepare features
    X_train, X_test, y_train, y_test, scaler, features = loader.prepare_train_test_split()
    
    # Train model
    trainer = PaySimFraudTrainer()
    model, metrics = trainer.train_xgboost(X_train, y_train, X_test, y_test)
    
    # Save model
    trainer.save_model()
    trainer.get_feature_importance(features)
    
    print("\n🎯 Training Complete!")
    print("   Model outputs probabilities like 0.5673, not just 0 or 1")