from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from typing import Optional, Dict, List
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
from loguru import logger
import hashlib
from pathlib import Path
import sys
from sqlalchemy.orm import Session
from sqlalchemy import func, desc, case # Added case for conditional sums

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))
from src.feature_engineering import FraudDetectionFeatures
from api.models import Transaction, SpamReport, AlertedNumber, SessionLocal, create_db_tables

# Connection Manager for WebSockets
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            await connection.send_text(message)

manager = ConnectionManager()

# Load trained model
model_path = Path('models/fraud_model.pkl')
scaler_path = Path('models/scaler.pkl')
feature_columns_path = Path('models/feature_columns.pkl')

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_columns = joblib.load(feature_columns_path)
    logger.info("✅ PaySim fraud detection model loaded successfully")
    MODEL_LOADED = True
except Exception as e:
    logger.warning(f"⚠️ Model loading failed: {e}")
    MODEL_LOADED = False

# Dependency to get the DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Dependency for FraudDetectionFeatures
def get_fraud_detector(db: Session = Depends(get_db)):
    return FraudDetectionFeatures(db, Transaction)

# Event handler to create tables on startup
@app.on_event("startup")
async def startup_event():
    create_db_tables()

@app.post("/predict", response_model=FraudResponse)
async def detect_fraud(
    transaction: TransactionRequest, 
    background_tasks: BackgroundTasks, 
    db: Session = Depends(get_db),
    feature_detector_instance: FraudDetectionFeatures = Depends(get_fraud_detector)
):
    """Real-time fraud detection with probability output (0.567 format)"""
    
    # Mask sensitive data
    masked_sender = mask_mobile(transaction.sender_mobile)
    masked_receiver = mask_mobile(transaction.receiver_mobile)
    
    # Set timestamp
    if transaction.timestamp is None:
        transaction.timestamp = datetime.now()
    
    # Convert to dictionary for feature extraction
    txn_dict = {
        'sender': transaction.sender_mobile,
        'receiver': transaction.receiver_mobile,
        'amount': transaction.amount,
        'timestamp': transaction.timestamp,
        'location': {'step': transaction.step, 'place': transaction.location} if transaction.step else None,
        'oldbalanceOrg': transaction.oldbalanceOrg,
        'newbalanceOrig': transaction.newbalanceOrig,
        'oldbalanceDest': transaction.oldbalanceDest,
        'newbalanceDest': transaction.newbalanceDest,
        'transaction_type': transaction.transaction_type
    }
    
    # Extract detection features
    features_dict = feature_detector_instance.extract_all_features(txn_dict)
    risk_score_from_features = feature_detector_instance.calculate_risk_score(features_dict)
    
    # Prepare features for ML model
    if MODEL_LOADED:
        # Create feature vector matching training
        feature_vector = create_paysim_feature_vector(transaction, features_dict, db)
        feature_scaled = scaler.transform(feature_vector.reshape(1, -1))
        
        # GET REAL PROBABILITY (this outputs like 0.5673!)
        probability = model.predict_proba(feature_scaled)[0][1]
        is_fraud = probability > 0.5
        
        # Combine ML probability with rule-based features
        final_probability = (probability * 0.7) + (risk_score_from_features / 100 * 0.3)
        final_probability = min(final_probability, 0.99)
        
    else:
        # Fallback to rule-based only
        final_probability = risk_score_from_features / 100
        is_fraud = final_probability > 0.5
    
    # Check spam reports from DB
    db_spam_report = db.query(SpamReport).filter(SpamReport.mobile_number == transaction.receiver_mobile).first()
    if db_spam_report and db_spam_report.report_count >= 3:
        report_count = db_spam_report.report_count
        if report_count >= 3:
            final_probability = min(final_probability + 0.2, 0.99)
            is_fraud = final_probability > 0.5
        if report_count >= 5:
            final_probability = min(final_probability + 0.3, 0.99)
            is_fraud = True
    
    # Determine action based on probability
    if final_probability > 0.85:
        action = "block"
    elif final_probability > 0.60:
        action = "warn"
    else:
        action = "allow"
    
    # Generate explanation
    explanation = generate_explanation(transaction, final_probability, features_dict, db_spam_report)
    
    # Calculate confidence interval
    ci = calculate_confidence_interval(final_probability)
    
    # Store transaction in DB
    db_transaction = Transaction(
        timestamp=transaction.timestamp,
        sender_mobile=transaction.sender_mobile,
        receiver_mobile=transaction.receiver_mobile,
        amount=transaction.amount,
        transaction_type=transaction.transaction_type,
        oldbalanceOrg=transaction.oldbalanceOrg,
        newbalanceOrig=transaction.newbalanceOrig,
        oldbalanceDest=transaction.oldbalanceDest,
        newbalanceDest=transaction.newbalanceDest,
        is_fraud=is_fraud,
        probability=final_probability,
        risk_score=int(final_probability * 100),
        explanation=explanation,
        action=action,
        step=transaction.step, # Store step
        location=transaction.location # Store location
    )
    db.add(db_transaction)
    db.commit()
    db.refresh(db_transaction)
    
    # Log prediction
    logger.info(f"Prediction: {masked_sender} -> {masked_receiver} | "
                f"Amount: ₹{transaction.amount:,.2f} | "
                f"Prob: {final_probability:.4f} | "
                f"Action: {action}")
    
    # Trigger alert if needed
    if action in ['warn', 'block']:
        # Store alert in DB
        db_alert = db.query(AlertedNumber).filter(AlertedNumber.mobile_number == transaction.receiver_mobile).first()
        if not db_alert:
            db_alert = AlertedNumber(mobile_number=transaction.receiver_mobile, reason=f"Transaction {action}ed with prob {final_probability:.3f}")
            db.add(db_alert)
            db.commit()
            db.refresh(db_alert)
        background_tasks.add_task(send_alert, masked_receiver, action, final_probability)
    
    return FraudResponse(
        is_fraud=is_fraud,
        probability=round(final_probability, 4),
        risk_score=int(final_probability * 100),
        explanation=explanation,
        action=action,
        masked_sender=masked_sender,
        masked_receiver=masked_receiver,
        detection_features=features_dict,
        confidence_interval=ci
    )

@app.post("/report_spam")
async def report_spam(report: SpamReport):
    """Report a mobile number as spam/fraud"""
    mobile = report.mobile_number
    
    if mobile not in spam_reports:
        spam_reports[mobile] = {'count': 0, 'reports': []}
    
    spam_reports[mobile]['count'] += 1
    spam_reports[mobile]['reports'].append({
        'timestamp': datetime.now(),
        'reason': report.reason or "Reported as spam"
    })
    
    # Alert others if threshold crossed
    if spam_reports[mobile]['count'] >= 3:
        alert_message = f"⚠️ ALERT: {mask_mobile(mobile)} has been reported as spam {spam_reports[mobile]['count']} times"
        logger.warning(alert_message)
        
        # Add to alerted numbers
        alerted_numbers.add(mobile)
    
    return {
        "message": "Spam report submitted successfully",
        "total_reports": spam_reports[mobile]['count'],
        "alert_triggered": spam_reports[mobile]['count'] >= 3
    }

@app.get("/stats")
async def get_stats(db: Session = Depends(get_db)):
    """Get system statistics"""
    total_transactions = db.query(Transaction).count()
    
    if total_transactions > 0:
        recent_transactions = db.query(Transaction).order_by(Transaction.timestamp.desc()).limit(100).all()
        avg_prob = np.mean([t.probability for t in recent_transactions])
        fraud_rate = np.mean([t.is_fraud for t in recent_transactions])
        
        return {
            "total_transactions": total_transactions,
            "avg_probability_last_100": round(avg_prob, 4),
            "fraud_rate_last_100": round(fraud_rate, 4),
            "active_alerts": db.query(AlertedNumber).count(),
            "total_spam_reports": db.query(func.sum(SpamReport.report_count)).scalar() or 0,
            "model_loaded": MODEL_LOADED
        }
    return {"message": "No transactions yet"}

@app.get("/alerts")
async def get_alerts(db: Session = Depends(get_db)):
    """Get current fraud alerts"""
    alerted_numbers_db = db.query(AlertedNumber).all()
    spam_reports_db = db.query(SpamReport).all()
    
    return {
        "alerted_numbers": [mask_mobile(alert.mobile_number) for alert in alerted_numbers_db],
        "total_alerts": len(alerted_numbers_db),
        "spam_reports": {mask_mobile(sr.mobile_number): sr.report_count for sr in spam_reports_db}
    }

@app.get("/analytics/transactions_summary")
async def get_transactions_summary(db: Session = Depends(get_db)):
    total_transactions = db.query(Transaction).count()
    fraud_transactions = db.query(Transaction).filter(Transaction.is_fraud == True).count()
    normal_transactions = total_transactions - fraud_transactions
    
    return {
        "total_transactions": total_transactions,
        "fraud_transactions": fraud_transactions,
        "normal_transactions": normal_transactions
    }

@app.get("/analytics/hourly_patterns")
async def get_hourly_patterns(db: Session = Depends(get_db)):
    # Extract hour from timestamp and count transactions
    transactions_by_hour = db.query(
        func.strftime('%H', Transaction.timestamp).label('hour'),
        func.count(Transaction.id).label('total_count'),
        func.sum(case((Transaction.is_fraud == True, 1), else_=0)).label('fraud_count')
    ).group_by('hour').order_by('hour').all()

    # Convert to a list of dicts for JSON serialization
    hourly_patterns = [
        {"hour": int(t.hour), "transactions": t.total_count, "fraud_count": t.fraud_count}
        for t in transactions_by_hour
    ]
    return hourly_patterns

@app.get("/analytics/amount_distribution")
async def get_amount_distribution(db: Session = Depends(get_db)):
    amounts = db.query(Transaction.amount).all()
    return {"amounts": [a[0] for a in amounts]}

def create_paysim_feature_vector(transaction: TransactionRequest, features_dict: dict, db: Session):
    """Create feature vector matching PaySim training format"""
    type_mapping = {
        "CASH-IN": 0,
        "CASH-OUT": 1,
        "DEBIT": 2,
        "PAYMENT": 3,
        "TRANSFER": 4
    }
    transaction_type = (transaction.transaction_type or "TRANSFER").upper()
    type_encoded = type_mapping.get(transaction_type, 4)

    # Balance Features (from input)
    balance_diff_orig = transaction.oldbalanceOrg - transaction.newbalanceOrig
    balance_diff_dest = transaction.newbalanceDest - transaction.oldbalanceDest
    is_balance_match = (abs(balance_diff_orig - transaction.amount) < 1).astype(int)
    has_balance_error = (abs(balance_diff_orig - transaction.amount) > 1).astype(int)

    # Query DB for sender's last transaction step
    last_sender_txn = db.query(Transaction).filter(
        Transaction.sender_mobile == transaction.sender_mobile
    ).order_by(desc(Transaction.timestamp)).first()

    time_since_last_txn = 0.0
    transaction_count_10min = 1.0 # Current transaction counts as 1

    if last_sender_txn and transaction.step is not None and last_sender_txn.step is not None:
        time_since_last_txn = float(max(transaction.step - last_sender_txn.step, 0))
        
        # Count transactions within the last 10 'steps' (time units)
        # Assuming 'step' is a numerical representation of time and 10 is the window
        transaction_count_10min = db.query(Transaction).filter(
            Transaction.sender_mobile == transaction.sender_mobile,
            Transaction.step >= (transaction.step - 10)
        ).count() + 1 # Add current transaction

    feature_values = [
        transaction.amount,
        np.log1p(transaction.amount),
        transaction.amount / 10000.0, # Scaled for consistency with training data preproc if any
        balance_diff_orig,
        balance_diff_dest,
        is_balance_match,
        type_encoded,
        time_since_last_txn,
        transaction_count_10min,
        float(features_dict['is_dormant']),
        float(features_dict['is_large_txn']),
        float(features_dict['is_new_receiver']),
        has_balance_error
    ]
    return np.array(feature_values, dtype=float)

def generate_explanation(transaction, probability, features, spam_reports):
    """Generate human-readable explanation for fraud decision"""
    reasons = []
    
    # Probability-based explanation
    if probability > 0.85:
        reasons.append("🔴 HIGH RISK: Strong fraud indicators detected")
    elif probability > 0.60:
        reasons.append("🟠 MEDIUM RISK: Multiple suspicious patterns")
    
    # Feature-based explanations
    if features['is_dormant']:
        reasons.append("📵 Account was dormant and suddenly active")
    
    if features['is_large_txn']:
        reasons.append(f"💰 Unusually large amount: ₹{transaction.amount:,.2f}")
    
    if features['is_new_receiver']:
        reasons.append("👤 First time transaction with this receiver")
    
    if features['is_burst']:
        reasons.append("⚡ High frequency transaction burst detected")
    
    if features['sudden_activation']:
        reasons.append("🔄 Sudden account activation after long inactivity")
    
    # Spam report check
    if transaction.receiver_mobile in spam_reports:
        count = spam_reports[transaction.receiver_mobile]['count']
        if count >= 3:
            reasons.append(f"📢 Receiver reported as spam ({count} times)")
    
    # Amount-based
    if transaction.amount > 100000:
        reasons.append("💎 Very large transaction amount")
    
    if not reasons:
        reasons.append("✅ Transaction matches normal behavior pattern")
    
    return " | ".join(reasons)

def calculate_confidence_interval(probability, n=100):
    """Calculate 95% confidence interval for probability"""
    std_error = np.sqrt(probability * (1 - probability) / n)
    z_score = 1.96
    margin = z_score * std_error
    return {
        'lower': max(0, round(probability - margin, 4)),
        'upper': min(1, round(probability + margin, 4))
    }

async def send_alert(masked_number, action, probability):
    """Send alert for suspicious activity"""
    alert_message = f"📢 ALERT: {masked_number} - {action.upper()} (prob: {probability:.3f})"
    logger.info(alert_message)
    await manager.broadcast(alert_message) # Broadcast alert via WebSocket

@app.websocket("/ws/alerts")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Keep the connection alive, or handle incoming messages if needed
            # For now, we just keep it open for server-sent alerts
            await websocket.receive_text() 
    except WebSocketDisconnect:
        manager.disconnect(websocket)
        logger.info(f"Client disconnected from WebSocket.")
