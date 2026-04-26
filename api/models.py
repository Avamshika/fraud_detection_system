from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from pathlib import Path

# Define the base for declarative models
Base = declarative_base()

class Transaction(Base):
    __tablename__ = 'transactions'

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.now)
    sender_mobile = Column(String, index=True)
    receiver_mobile = Column(String, index=True)
    amount = Column(Float)
    transaction_type = Column(String)
    oldbalanceOrg = Column(Float)
    newbalanceOrig = Column(Float)
    oldbalanceDest = Column(Float)
    newbalanceDest = Column(Float)
    is_fraud = Column(Boolean)
    probability = Column(Float)
    risk_score = Column(Integer)
    explanation = Column(String)
    action = Column(String) # allow, warn, block

class SpamReport(Base):
    __tablename__ = 'spam_reports'

    id = Column(Integer, primary_key=True, index=True)
    mobile_number = Column(String, index=True, unique=True)
    report_count = Column(Integer, default=0)
    last_reported = Column(DateTime, default=datetime.now)
    reasons = Column(String) # Comma-separated reasons

class AlertedNumber(Base):
    __tablename__ = 'alerted_numbers'

    id = Column(Integer, primary_key=True, index=True)
    mobile_number = Column(String, index=True, unique=True)
    alert_timestamp = Column(DateTime, default=datetime.now)
    reason = Column(String)

# Database setup
DATABASE_URL = "sqlite:///./paysim_fraud.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def create_db_tables():
    Base.metadata.create_all(bind=engine)
    print("Database tables created or already exist.")

# Dependency to get the DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
