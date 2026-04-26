import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import desc
from typing import Optional

# Assume Transaction model is available in the API scope or imported correctly
# from api.models import Transaction 
# For now, we'll pass the Transaction model to the constructor for better decoupling
# Or we can import it directly if the dependency structure allows

class FraudDetectionFeatures:
    """Implements various detection features for PaySim dataset, querying a database for history."""
    
    def __init__(self, db: Session, TransactionModel):
        self.db = db
        self.TransactionModel = TransactionModel
        
    def _get_user_transactions(self, sender: str, limit: int = 20) -> list:
        """Helper to fetch recent transactions for a sender from the database."""
        # This will fetch Transaction objects, not raw dicts.
        # We need to ensure the fetched objects can be treated like the old dictionaries
        # or adapt the feature logic accordingly.
        return self.db.query(self.TransactionModel).filter(
            self.TransactionModel.sender_mobile == sender
        ).order_by(desc(self.TransactionModel.timestamp)).limit(limit).all()

    def _get_receiver_transactions(self, receiver: str, limit: int = 20) -> list:
        """Helper to fetch recent transactions for a receiver from the database."""
        return self.db.query(self.TransactionModel).filter(
            self.TransactionModel.receiver_mobile == receiver
        ).order_by(desc(self.TransactionModel.timestamp)).limit(limit).all()
        
    def dormant_account_detection(self, sender: str, current_timestamp: datetime, days_inactive: int = 30) -> bool:
        """Feature 1: Detect if account was dormant and suddenly active."""
        last_txn = self.db.query(self.TransactionModel).filter(
            self.TransactionModel.sender_mobile == sender
        ).order_by(desc(self.TransactionModel.timestamp)).first()
        
        if last_txn is None:
            return True  # New account, potentially suspicious
        
        days_since_last = (current_timestamp - last_txn.timestamp).days
        return days_since_last > days_inactive
    
    def large_transaction_detection(self, amount: float, sender: str) -> bool:
        """Feature 2: Detect unusually large transactions."""
        user_txns = self._get_user_transactions(sender, limit=20)
        
        if len(user_txns) < 3:
            return amount > 50000  # Threshold for new users, consider making configurable
        
        amounts = [t.amount for t in user_txns]
        avg_amount = np.mean(amounts)
        std_amount = np.std(amounts)
        
        threshold = avg_amount + (3 * std_amount)
        return amount > threshold
    
    def new_receiver_detection(self, sender: str, receiver: str) -> bool:
        """Feature 3: Check if receiver is new for this sender."""
        # Check if the sender has ever transacted with this receiver before
        exists = self.db.query(self.TransactionModel).filter(
            self.TransactionModel.sender_mobile == sender,
            self.TransactionModel.receiver_mobile == receiver
        ).first()
        
        return exists is None
    
    def location_anomaly_detection(self, sender: str, current_step: Optional[int]) -> bool:
        """Feature 4: Detect impossible location changes (using 'step' as time proxy for PaySim)."""
        last_txn = self.db.query(self.TransactionModel).filter(
            self.TransactionModel.sender_mobile == sender
        ).order_by(desc(self.TransactionModel.timestamp)).first()
        
        if last_txn is None or last_txn.step is None or current_step is None:
            return False # Not enough info
        
        # Simplified: if 'step' jumps significantly compared to transaction frequency
        # For PaySim, 'location' is not real, so using step as a proxy for impossible travel
        time_diff = current_step - last_txn.step
        
        # If there's a big time jump for the same user in a short step difference
        # This is a heuristic for PaySim's abstract "location" based on 'step'
        if time_diff < 10 and time_diff > 1: # Consider a short "step" interval but non-zero
             # A more complex version would compare actual coordinates/IPs if available
            return True
            
        return False
    
    def burst_detection(self, sender: str, current_timestamp: datetime, time_window_minutes: int = 30) -> bool:
        """Feature 5: Detect high frequency transactions (bursts)."""
        time_threshold = current_timestamp - timedelta(minutes=time_window_minutes)
        
        recent_txns_count = self.db.query(self.TransactionModel).filter(
            self.TransactionModel.sender_mobile == sender,
            self.TransactionModel.timestamp >= time_threshold
        ).count()
        
        return recent_txns_count > 5 # More than 5 transactions in the window
    
    def sudden_activation_detection(self, sender: str, current_timestamp: datetime, days_inactive: int = 90) -> bool:
        """Additional: Detect sudden activation after long inactivity."""
        user_txns = self._get_user_transactions(sender, limit=100) # Fetch more for gap analysis
        
        if len(user_txns) < 2:
            return False # Need at least two transactions to detect a gap
        
        # Transactions are ordered descending by timestamp, so iterate backwards for chronological gaps
        for i in range(len(user_txns) - 1, 0, -1):
            gap = (user_txns[i-1].timestamp - user_txns[i].timestamp).days
            if gap > days_inactive:
                return True
        
        return False
    
    def extract_all_features(self, transaction_data: dict) -> dict:
        """Extract all features for ML model. transaction_data is the incoming transaction dict."""
        
        # Note: transaction_data will come from the API request, not from DB for this method.
        # We need to ensure we pass the DB session and TransactionModel here.
        
        features = {
            'is_dormant': self.dormant_account_detection(transaction_data['sender'], transaction_data['timestamp']),
            'is_large_txn': self.large_transaction_detection(transaction_data['amount'], transaction_data['sender']),
            'is_new_receiver': self.new_receiver_detection(transaction_data['sender'], transaction_data['receiver']),
            'has_location_anomaly': self.location_anomaly_detection(transaction_data['sender'], transaction_data.get('location', {}).get('step')),
            'is_burst': self.burst_detection(transaction_data['sender'], transaction_data['timestamp']),
            'sudden_activation': self.sudden_activation_detection(transaction_data['sender'], transaction_data['timestamp']),
            'amount': transaction_data['amount'],
            'amount_log': np.log1p(transaction_data['amount'])
        }
        return features
    
    def calculate_risk_score(self, features: dict) -> int:
        """Calculate risk score based on features (0-100)."""
        score = 0
        
        if features['is_dormant']:
            score += 25
        if features['is_large_txn']:
            score += 30
        if features['is_new_receiver']:
            score += 20
        if features['has_location_anomaly']:
            score += 15
        if features['is_burst']:
            score += 10
        # Consider sudden_activation for risk score too
        if features['sudden_activation']:
            score += 15
        
        return min(score, 100)