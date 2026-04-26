import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
from pathlib import Path

class PaySimDataLoader:
    """Loads and processes PaySim mobile money transaction dataset"""
    
    def __init__(self, data_path='data/raw/PS_20174392719_1491204439457_log.csv'):
        self.data_path = Path(data_path)
        self.df = None
        
    def load_data(self, sample_size=None):
        """Load PaySim dataset with mobile money transactions"""
        print("📥 Loading PaySim Mobile Money Dataset...")
        
        # Load full dataset or sample for faster training
        self.df = pd.read_csv(self.data_path)
        
        if sample_size:
            # Stratified sampling to maintain fraud rate
            fraud = self.df[self.df['isFraud'] == 1]
            non_fraud = self.df[self.df['isFraud'] == 0].sample(
                min(sample_size - len(fraud), len(self.df[self.df['isFraud'] == 0])),
                random_state=42
            )
            self.df = pd.concat([fraud, non_fraud]).sample(frac=1, random_state=42)
        
        print(f"✅ Loaded {len(self.df)} transactions")
        print(f"   Fraud transactions: {self.df['isFraud'].sum():,} ({self.df['isFraud'].mean()*100:.3f}%)")
        print(f"   Transaction types: {self.df['type'].unique()}")
        
        return self.df
    
    def preprocess_features(self):
        """Engineer features from PaySim data"""
        
        df = self.df.copy()
        
        # 1. Transaction Amount Features
        df['amount_log'] = np.log1p(df['amount'])
        df['amount_scaled'] = (df['amount'] - df['amount'].mean()) / df['amount'].std()
        
        # 2. Balance Features (for dormant account detection)
        df['balance_diff_orig'] = df['oldbalanceOrg'] - df['newbalanceOrig']
        df['balance_diff_dest'] = df['newbalanceDest'] - df['oldbalanceDest']
        df['is_balance_match'] = (abs(df['balance_diff_orig'] - df['amount']) < 1).astype(int)
        
        # 3. Transaction Type Encoding (CASH-IN, CASH-OUT, DEBIT, PAYMENT, TRANSFER)
        le = LabelEncoder()
        df['type_encoded'] = le.fit_transform(df['type'])
        
        # 4. Mobile Number Features (for PaySim, nameOrig and nameDest are anonymized mobile numbers)
        df['sender_prefix'] = df['nameOrig'].str.extract(r'C(\d+)').astype(float)
        df['receiver_prefix'] = df['nameDest'].str.extract(r'C(\d+)').astype(float)
        
        # 5. Velocity Features (Burst detection)
        # Sort by step (time unit)
        df = df.sort_values('step')
        df['time_since_last_txn'] = df.groupby('nameOrig')['step'].diff().fillna(0)
        df['transaction_count_10min'] = df.groupby('nameOrig')['step'].transform(
            lambda x: x.rolling(window=10, min_periods=1).count()
        )
        
        # 6. Dormant Account Detection
        df['is_dormant'] = (df['oldbalanceOrg'] == 0) & (df['amount'] > 0)
        
        # 7. Large Transaction Detection
        df['is_large_txn'] = df['amount'] > df.groupby('nameOrig')['amount'].transform(
            lambda x: x.mean() + 3*x.std() if len(x) > 1 else float('inf')
        ).fillna(False)
        
        # 8. New Receiver Detection
        df['is_new_receiver'] = ~df.groupby('nameOrig')['nameDest'].transform(
            lambda x: x.duplicated(keep='first')
        )
        
        # 9. Error Balance Detection (Fraud often has mismatched balances)
        df['has_balance_error'] = (abs(df['balance_diff_orig'] - df['amount']) > 1).astype(int)
        
        # Target variable
        y = df['isFraud'].values
        
        # Select features for training
        feature_cols = ['amount', 'amount_log', 'amount_scaled', 'balance_diff_orig', 
                       'balance_diff_dest', 'is_balance_match', 'type_encoded',
                       'time_since_last_txn', 'transaction_count_10min', 'is_dormant',
                       'is_large_txn', 'is_new_receiver', 'has_balance_error']
        
        X = df[feature_cols].fillna(0)
        
        print(f"\n📊 Feature engineering complete:")
        print(f"   Features: {X.shape[1]}")
        print(f"   Fraud rate in features: {y.mean()*100:.3f}%")
        
        return X, y, feature_cols
    
    def prepare_train_test_split(self, test_size=0.2):
        """Split data for training and testing"""
        X, y, feature_cols = self.preprocess_features()
        
        # Stratified split to maintain fraud ratio
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Save scaler and feature columns
        joblib.dump(scaler, 'models/scaler.pkl')
        joblib.dump(feature_cols, 'models/feature_columns.pkl')
        
        print(f"\n✅ Training set: {X_train.shape[0]:,} samples")
        print(f"✅ Test set: {X_test.shape[0]:,} samples")
        print(f"   Fraud in training: {y_train.mean()*100:.3f}%")
        print(f"   Fraud in test: {y_test.mean()*100:.3f}%")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_cols

# Test the loader
if __name__ == "__main__":
    loader = PaySimDataLoader()
    loader.load_data(sample_size=100000)  # Use 100k samples for quick testing
    X_train, X_test, y_train, y_test, scaler, features = loader.prepare_train_test_split()
    print(f"\n🎯 Feature matrix shape: {X_train.shape}")