
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey, JSON, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime

# Database connection
DATABASE_URL = "postgresql://loan_user:loan_password@localhost:5440/loan_db"

# Create engine
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# ==================== MODELS ====================
class Application(Base):
    __tablename__ = "applications"
    
    id = Column(Integer, primary_key=True, index=True)
    application_no = Column(String(50), unique=True)
    customer_name = Column(String(100), nullable=False)
    customer_phone = Column(String(20))
    customer_email = Column(String(100))
    loan_type = Column(String(50))
    loan_amount = Column(Float)
    application_date = Column(DateTime, default=datetime.now)
    status = Column(String(20), default="DRAFT")

class Customer(Base):
    __tablename__ = "customers"
    
    id = Column(Integer, primary_key=True, index=True)
    application_id = Column(Integer, ForeignKey("applications.id"))
    full_name = Column(String(100))
    phone = Column(String(20))
    email = Column(String(100))
    pan_number = Column(String(10))
    aadhar_number = Column(String(12))
    driving_license = Column(String(20))
    passport_number = Column(String(20))
    voter_id = Column(String(20))

class Document(Base):
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    application_id = Column(Integer, ForeignKey("applications.id"))
    document_type = Column(String(50))
    file_path = Column(String(500))
    extracted_data = Column(JSON)
    verification_status = Column(String(20), default="PENDING")
    uploaded_at = Column(DateTime, default=datetime.now)

class IncomeDetail(Base):
    __tablename__ = "income_details"
    
    id = Column(Integer, primary_key=True, index=True)
    application_id = Column(Integer, ForeignKey("applications.id"))
    income_type = Column(String(20))
    monthly_income = Column(Float)
    annual_income = Column(Float)
    employer_name = Column(String(200))
    business_name = Column(String(200))
    gst_number = Column(String(20))
    verified = Column(Boolean, default=False)

class ExistingLoan(Base):
    __tablename__ = "existing_loans"
    
    id = Column(Integer, primary_key=True, index=True)
    application_id = Column(Integer, ForeignKey("applications.id"))
    lender_name = Column(String(200))
    loan_amount = Column(Float)
    outstanding_amount = Column(Float)
    emi_amount = Column(Float)
    verified = Column(Boolean, default=False)

class Checklist(Base):
    __tablename__ = "checklist"
    
    id = Column(Integer, primary_key=True, index=True)
    application_id = Column(Integer, ForeignKey("applications.id"))
    document_name = Column(String(100))
    category = Column(String(50))
    is_mandatory = Column(Boolean, default=True)
    is_uploaded = Column(Boolean, default=False)
    is_verified = Column(Boolean, default=False)

# Dependency to get DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Add this class to database.py
class BankStatement(Base):
    __tablename__ = "bank_statements"
    
    id = Column(Integer, primary_key=True, index=True)
    application_id = Column(Integer, ForeignKey("applications.id"))
    account_number = Column(String(20))
    ifsc_code = Column(String(20))
    bank_name = Column(String(50))
    avg_monthly_credits = Column(Float)
    avg_salary = Column(Float)
    current_balance = Column(Float)
    avg_balance = Column(Float)
    bounce_count = Column(Integer)
    transaction_count = Column(Integer)
    fraud_flags = Column(JSON)
    extracted_data = Column(JSON)
    statement_month = Column(DateTime)
    verified = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.now)        
