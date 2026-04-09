import os
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# This prevents torch from loading until absolutely needed
os.environ["TORCH_USE_CUDA_DSA"] = "0"
from classifier import classify_document
from typing import List, Optional
from parsers.bank_statement_parser import BankStatementParser

from parsers.itr_hybrid_parser import ITRHybridParser
from database.database import ITR


from parsers.form16_parser import Form16Parser
from database.database import Form16

from parsers.cibil_parser import CIBILParser
from database.database import CIBILReport

from parsers.property_tax_parser import PropertyTaxParser
from database.database import PropertyTax

from parsers.sale_deed_layoutlm import SaleDeedLayoutLMParser
from database.database import SaleDeed

from parsers.encumbrance_parser import EncumbranceParser
from database.database import EncumbranceCertificate

from parsers.valuation_parser import ValuationParser
from database.database import ValuationReport

from parsers.gst_parser import GSTParser
from database.database import GSTCertificate

from parsers.udyam_parser import UdyamParser
from database.database import UdyamCertificate

from parsers.establishment_final import EstablishmentParser

from parsers.partnership_reliable import PartnershipReliableParser
from database.database import PartnershipDeed
from storage import storage

from database.database import (
    Application, Customer, Document, IncomeDetail, 
    ExistingLoan, Checklist, CIBILReport, 
    PropertyTax, SaleDeed, EncumbranceCertificate, 
    ValuationReport, GSTCertificate, UdyamCertificate,
    ShopEstablishment  # Add this line
)

from services.customer_service import CustomerService

"""
Complete Document Verification API with Database Storage
Handles: Aadhar, PAN, Driving License, Passport, Voter ID
Stores extracted data in PostgreSQL
"""
import os
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks, BackgroundTasks
from contextlib import asynccontextmanager
from ultralytics import YOLO
from paddleocr import PaddleOCR
import cv2
import numpy as np
import uvicorn
import re
from datetime import datetime
import shutil
from sqlalchemy.orm import Session
import uuid

# Import database models and parsers
from database.database import SessionLocal, Application, Customer, Document, IncomeDetail, ExistingLoan, Checklist, BankStatement, get_db
from parsers.document_parsers import parse_document

# Add with other imports
#from services.credit_score_service import CreditScoreService
#from database.database import CreditScore
from datetime import date

# ==================== CONFIGURATION ====================
UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Global variables
models = {}
ocr_reader = None

# Model paths
MODEL_PATHS = {
    "aadhar": "models/Aadhaar_Card.pt",
    "pan": "models/Pan_Card.pt",
    "driving_license": "models/Driving_License.pt",
    "passport": "models/Passport.pt",
    "voter_id": "models/Voter_Id.pt"
}

# ==================== LIFESPAN ====================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all models on startup"""
    global models, ocr_reader
    
    print("="*60)
    print("🚀 STARTING DOCUMENT VERIFICATION API WITH DATABASE")
    print("="*60)
    
    # Load YOLO models
    for doc_type, path in MODEL_PATHS.items():
        if os.path.exists(path):
            print(f"📦 Loading {doc_type} model...")
            try:
                models[doc_type] = YOLO(path)
                print(f"   ✅ Loaded with {len(models[doc_type].names)} classes")
            except Exception as e:
                print(f"   ❌ Failed: {e}")
        else:
            print(f"⚠️ {doc_type} model not found at {path}")
    
    # Initialize PaddleOCR
    print("\n📦 Initializing PaddleOCR...")
    try:
        ocr_reader = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            show_log=False,
            use_gpu=False
        )
        print("✅ PaddleOCR ready!")
    except Exception as e:
        print(f"❌ PaddleOCR failed: {e}")
    
    print(f"\n✅ Loaded models: {list(models.keys())}")
    print("="*60)
    
    yield
    
    print("\n🔄 Shutting down API...")

# ==================== FASTAPI APP ====================
app = FastAPI(
    title="Loan Document Verification API",
    description="Upload documents → Extract text → Store in PostgreSQL",
    version="3.0.0",
    lifespan=lifespan
)

# ==================== HELPER FUNCTIONS ====================
def clean_extracted_text(text, field_type):
    """Clean and format extracted text based on field type"""
    if not text:
        return ""
    
    text = text.strip().upper()
    
    if field_type in ["Aadhaar_Number", "PAN", "DL No", "Passport No", "Voter ID"]:
        return re.sub(r'[^A-Z0-9]', '', text)
    
    elif field_type in ["DOB", "Date of Issue", "Date of Expiry"]:
        date_pattern = r'\d{2}[/-]\d{2}[/-]\d{4}'
        match = re.search(date_pattern, text)
        return match.group() if match else text
    
    elif field_type == "Gender":
        if 'F' in text[:1]:
            return "FEMALE"
        elif 'M' in text[:1]:
            return "MALE"
        return text
    
    elif field_type in ["Name", "Father's Name", "Place of Issue", "Address"]:
        return text.title()
    
    return text

def process_document(image_path, doc_type):
    """Run YOLO + OCR on document"""
    if doc_type not in models:
        return {"error": f"Model for {doc_type} not loaded"}
    
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Could not read image"}
        
        # Run YOLO detection
        results = models[doc_type](img)
        
        extracted_data = {}
        detections = []
        
        if len(results[0].boxes) > 0:
            for box in results[0].boxes:
                class_id = int(box.cls)
                class_name = results[0].names[class_id]
                confidence = float(box.conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Crop and OCR
                cropped = img[y1:y2, x1:x2]
                temp_crop = os.path.join(UPLOAD_DIR, f"crop_{datetime.now().timestamp()}.jpg")
                cv2.imwrite(temp_crop, cropped)
                
                ocr_result = ocr_reader.ocr(temp_crop, cls=False)
                
                text = ""
                if ocr_result and ocr_result[0]:
                    texts = [line[1][0] for line in ocr_result[0]]
                    text = ' '.join(texts)
                    text = clean_extracted_text(text, class_name)
                
                # Clean up temp crop
                if os.path.exists(temp_crop):
                    os.remove(temp_crop)
                
                extracted_data[class_name] = text
                detections.append({
                    "field": class_name,
                    "confidence": round(confidence, 3),
                    "text": text
                })
        
        return {
            "success": True,
            "extracted_data": extracted_data,
            "detections": detections,
            "total_fields": len(detections)
        }
        
    except Exception as e:
        return {"error": str(e)}

# ==================== API ENDPOINTS ====================
@app.get("/")
async def root():
    return {
        "name": "Loan Document Verification API",
        "version": "3.0.0",
        "status": "running",
        "loaded_models": list(models.keys()),
        "endpoints": {
            "POST /applications/": "Create new loan application",
            "POST /verify/{doc_type}": "Upload document (auto-stores in DB)",
            "GET /applications/{app_id}": "Get application details"
        }
    }

@app.post("/applications/")
async def create_application(
    customer_name: str,
    customer_phone: str,
    loan_type: str,
    loan_amount: float,
    db: Session = Depends(get_db)
):
    """Create a new loan application"""
    # Generate unique application number
    app_no = f"APP{datetime.now().strftime('%Y%m%d%H%M%S')}{uuid.uuid4().hex[:4]}"
    
    # Create application
    application = Application(
        application_no=app_no,
        customer_name=customer_name,
        customer_phone=customer_phone,
        loan_type=loan_type,
        loan_amount=loan_amount,
        status="DRAFT"
    )
    
    db.add(application)
    db.commit()
    db.refresh(application)
    
    # Create checklist based on loan type
    if loan_type == "Individual":
        docs = ["aadhar", "pan", "bank_statement"]
    elif loan_type == "Business":
        docs = ["aadhar", "pan", "itr", "bank_statement", "gst"]
    else:
        docs = ["aadhar", "pan"]
    
    for doc in docs:
        checklist = Checklist(
            application_id=application.id,
            document_name=doc,
            category="KYC",
            is_mandatory=True
        )
        db.add(checklist)
    
    db.commit()
    
    return {
        "application_id": application.id,
        "application_no": app_no,
        "message": "Application created successfully"
    }

# This should be in your main.py around line 248-278
@app.post("/verify/bank-statement")
async def verify_bank_statement(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and parse bank statement
    Supports: CSV, PDF, JPG, PNG
    """
    # Validate file type
    allowed_types = ['image/jpeg', 'image/png', 'application/pdf', 'text/csv']
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail="File must be CSV, PDF, or image")
    
    # Check application exists
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    try:
        # Save file temporarily
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_ext = file.filename.split('.')[-1]
        temp_path = os.path.join(UPLOAD_DIR, f"bank_{timestamp}.{file_ext}")
        
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Parse bank statement
        from parsers.bank_statement_parser import BankStatementParser
        parser = BankStatementParser()
        result = parser.parse_statement(temp_path)
        
        if not result.get('success'):
            raise HTTPException(status_code=400, detail=result.get('error', 'Parsing failed'))
        
        # Store in database
        bank_stmt = BankStatement(
            application_id=application_id,
            account_number=result.get('account_info', {}).get('account_number'),
            ifsc_code=result.get('account_info', {}).get('ifsc'),
            bank_name=result.get('account_info', {}).get('bank_name'),
            avg_monthly_credits=result.get('metrics', {}).get('avg_monthly_credits'),
            avg_salary=result.get('metrics', {}).get('avg_salary'),
            current_balance=result.get('metrics', {}).get('current_balance'),
            avg_balance=result.get('metrics', {}).get('avg_balance'),
            bounce_count=result.get('metrics', {}).get('bounce_count'),
            transaction_count=result.get('metrics', {}).get('transaction_count'),
            fraud_flags=result.get('fraud_flags'),
            extracted_data=result,
            verified=True
        )
        db.add(bank_stmt)
        
        # Update checklist
        checklist = db.query(Checklist).filter(
            Checklist.application_id == application_id,
            Checklist.document_name == "bank_statement"
        ).first()
        if checklist:
            checklist.is_uploaded = True
            checklist.is_verified = True
        
        db.commit()
        
        # Clean up
        os.remove(temp_path)
        
        return {
            "success": True,
            "application_id": application_id,
            "account_info": result.get('account_info'),
            "metrics": result.get('metrics'),
            "fraud_flags": result.get('fraud_flags'),
            "summary": result.get('summary')
        }
        
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=str(e))




   
@app.post("/verify/form16")
async def verify_form16(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and parse Form 16 PDF
    Extracts income, tax, and employment details
    """
    # Check application exists
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    # Validate file type
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be PDF")
    
    # Save file temporarily
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(UPLOAD_DIR, f"form16_{timestamp}.pdf")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Parse Form16
    parser = Form16Parser()
    result = parser.parse(file_path)
    
    if not result.get("success"):
        # Clean up and return error
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to parse Form16"))
    
    extracted = result["extracted_data"]
    
    # Store in database
    form16_record = Form16(
        application_id=application_id,
        certificate_no=extracted.get("certificate_no"),
        assessment_year=extracted.get("assessment_year"),
        gross_salary=extracted.get("gross_salary"),
        taxable_income=extracted.get("taxable_income"),
        tds_deducted=extracted.get("tds_deducted"),
        hra=extracted.get("hra"),
        deduction_80c=extracted.get("deduction_80c"),
        employer_pan=extracted.get("employer_pan"),
        employer_tan=extracted.get("employer_tan"),
        employee_pan=extracted.get("employee_pan"),
        raw_extracted_data=extracted,
        file_path=file_path,
        verified=True
    )
    db.add(form16_record)
    
    # Also update income_details table
    income = db.query(IncomeDetail).filter(IncomeDetail.application_id == application_id).first()
    if income:
        income.annual_income = extracted.get("gross_salary")
        income.verified = True
    else:
        income = IncomeDetail(
            application_id=application_id,
            income_type="SALARIED",
            annual_income=extracted.get("gross_salary"),
            verified=True
        )
        db.add(income)
    
    # Update checklist
    checklist = db.query(Checklist).filter(
        Checklist.application_id == application_id,
        Checklist.document_name == "form16"
    ).first()
    if checklist:
        checklist.is_uploaded = True
        checklist.is_verified = True
    
    db.commit()
    
    return {
        "success": True,
        "application_id": application_id,
        "extracted_data": extracted,
        "message": "Form16 processed successfully"
    }


@app.get("/form16/{application_id}")
async def get_form16(application_id: int, db: Session = Depends(get_db)):
    """Get Form16 data for an application"""
    form16 = db.query(Form16).filter(Form16.application_id == application_id).first()
    if not form16:
        raise HTTPException(status_code=404, detail="Form16 not found")
    
    return {
        "application_id": application_id,
        "certificate_no": form16.certificate_no,
        "assessment_year": form16.assessment_year,
        "gross_salary": form16.gross_salary,
        "taxable_income": form16.taxable_income,
        "tds_deducted": form16.tds_deducted,
        "hra": form16.hra,
        "deduction_80c": form16.deduction_80c,
        "employer_pan": form16.employer_pan,
        "employee_pan": form16.employee_pan,
        "verified": form16.verified,
        "created_at": form16.created_at
    }  



@app.post("/verify/itr")
async def verify_itr(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and parse ITR PDF
    Extracts PAN, income, tax details
    """
    # Check application exists
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be PDF")
    
    # Save file temporarily
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(UPLOAD_DIR, f"itr_{timestamp}.pdf")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Parse ITR
    parser = ITRHybridParser()
    result = parser.parse(file_path)
    
    if not result.get("success"):
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to parse ITR"))
    
    extracted = result["extracted_data"]
    
    # Store in database
    itr_record = ITR(
        application_id=application_id,
        pan=extracted.get("pan"),
        assessment_year=extracted.get("assessment_year"),
        name=extracted.get("name"),
        acknowledgement_number=extracted.get("acknowledgement_number"),
        form_number=extracted.get("form_number"),
        filing_status=extracted.get("filing_status"),
        total_income=extracted.get("total_income"),
        net_tax_payable=extracted.get("net_tax_payable"),
        interest_fee=extracted.get("interest_fee"),
        taxable_income=extracted.get("taxable_income"),
        raw_extracted_data=extracted,
        file_path=file_path,
        verified=True
    )
    db.add(itr_record)
    
    # Also update income_details table
    income = db.query(IncomeDetail).filter(IncomeDetail.application_id == application_id).first()
    if income:
        income.annual_income = extracted.get("total_income")
        income.verified = True
    else:
        income = IncomeDetail(
            application_id=application_id,
            income_type="BUSINESS" if "ITR-3" in (extracted.get("form_number") or "") else "SALARIED",
            annual_income=extracted.get("total_income"),
            verified=True
        )
        db.add(income)
    
    db.commit()
    
    return {
        "success": True,
        "application_id": application_id,
        "extracted_data": extracted,
        "message": "ITR processed successfully"
    }


@app.get("/itr/{application_id}")
async def get_itr(application_id: int, db: Session = Depends(get_db)):
    """Get ITR data for an application"""
    itr = db.query(ITR).filter(ITR.application_id == application_id).first()
    if not itr:
        raise HTTPException(status_code=404, detail="ITR not found")
    
    return {
        "application_id": application_id,
        "pan": itr.pan,
        "name": itr.name,
        "assessment_year": itr.assessment_year,
        "total_income": itr.total_income,
        "net_tax_payable": itr.net_tax_payable,
        "taxable_income": itr.taxable_income,
        "filing_status": itr.filing_status,
        "verified": itr.verified
    }




@app.post("/verify/cibil")
async def verify_cibil(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and parse CIBIL report PDF
    Extracts credit score, PAN, account summary
    """
    # Check application exists
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    # Validate file type
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be PDF")
    
    # Save file temporarily
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(UPLOAD_DIR, f"cibil_{timestamp}.pdf")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Parse CIBIL report
    parser = CIBILParser()
    result = parser.parse(file_path)
    
    if not result.get("success"):
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to parse CIBIL report"))
    
    extracted = result["extracted_data"]
    
    # Parse date
    report_date = None
    if extracted.get("report_date"):
        try:
            report_date = datetime.strptime(extracted["report_date"], "%d/%m/%Y").date()
        except:
            pass
    
    # Store in database
    cibil_record = CIBILReport(
        application_id=application_id,
        pan=extracted.get("pan"),
        name=extracted.get("name"),
        cibil_score=extracted.get("cibil_score"),
        control_number=extracted.get("control_number"),
        report_date=report_date,
        total_accounts=extracted.get("total_accounts"),
        active_accounts=extracted.get("active_accounts"),
        closed_accounts=extracted.get("closed_accounts"),
        account_summary=extracted.get("account_summary"),
        raw_extracted_data=extracted,
        file_path=file_path,
        verified=True
    )
    db.add(cibil_record)
    
    # Update checklist
    checklist = db.query(Checklist).filter(
        Checklist.application_id == application_id,
        Checklist.document_name == "cibil"
    ).first()
    if checklist:
        checklist.is_uploaded = True
        checklist.is_verified = True
    else:
        # Create checklist entry if not exists
        checklist = Checklist(
            application_id=application_id,
            document_name="cibil",
            category="Credit",
            is_mandatory=True,
            is_uploaded=True,
            is_verified=True
        )
        db.add(checklist)
    
    db.commit()
    
    return {
        "success": True,
        "application_id": application_id,
        "cibil_score": extracted.get("cibil_score"),
        "pan": extracted.get("pan"),
        "name": extracted.get("name"),
        "total_accounts": extracted.get("total_accounts"),
        "message": "CIBIL report processed successfully"
    }


@app.get("/cibil/{application_id}")
async def get_cibil(application_id: int, db: Session = Depends(get_db)):
    """Get CIBIL report for an application"""
    cibil = db.query(CIBILReport).filter(CIBILReport.application_id == application_id).first()
    if not cibil:
        raise HTTPException(status_code=404, detail="CIBIL report not found")
    
    return {
        "application_id": application_id,
        "pan": cibil.pan,
        "name": cibil.name,
        "cibil_score": cibil.cibil_score,
        "control_number": cibil.control_number,
        "report_date": cibil.report_date,
        "total_accounts": cibil.total_accounts,
        "active_accounts": cibil.active_accounts,
        "closed_accounts": cibil.closed_accounts,
        "account_summary": cibil.account_summary,
        "verified": cibil.verified
    }




@app.post("/verify/property-tax")
async def verify_property_tax(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and parse Property Tax Receipt
    Extracts owner name, receipt number, date, amounts
    """
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    # Check file type
    if not file.filename.endswith(('.pdf', '.jpg', '.jpeg', '.png')):
        raise HTTPException(status_code=400, detail="File must be PDF or image")
    
    # Save file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_ext = file.filename.split('.')[-1]
    file_path = os.path.join(UPLOAD_DIR, f"property_tax_{timestamp}.{file_ext}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    # Parse receipt
    parser = PropertyTaxParser()
    result = parser.parse(file_path)
    
    if not result.get("success"):
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to parse receipt"))
    
    extracted = result["extracted_data"]
    
    # Parse date
    paid_date = None
    if extracted.get("paid_date"):
        try:
            paid_date = datetime.strptime(extracted["paid_date"], "%d/%m/%y").date()
        except:
            try:
                paid_date = datetime.strptime(extracted["paid_date"], "%d/%m/%Y").date()
            except:
                pass
    
    # Store in database
    tax_record = PropertyTax(
        application_id=application_id,
        owner_name=extracted.get("owner_name"),
        receipt_number=extracted.get("receipt_number"),
        paid_date=paid_date,
        total_paid=extracted.get("total_paid"),
        tax_amount=extracted.get("tax_amount"),
        property_address=extracted.get("property_address"),
        extracted_data=extracted,
        file_path=file_path,
        verified=True
    )
    db.add(tax_record)
    db.commit()
    
    return {
        "success": True,
        "application_id": application_id,
        "owner_name": extracted.get("owner_name"),
        "receipt_number": extracted.get("receipt_number"),
        "paid_date": extracted.get("paid_date"),
        "total_paid": extracted.get("total_paid"),
        "message": "Property Tax Receipt processed successfully"
    }


@app.get("/property-tax/{application_id}")
async def get_property_tax(application_id: int, db: Session = Depends(get_db)):
    """Get property tax receipt for an application"""
    tax = db.query(PropertyTax).filter(PropertyTax.application_id == application_id).first()
    if not tax:
        raise HTTPException(status_code=404, detail="Property Tax receipt not found")
    
    return {
        "application_id": application_id,
        "owner_name": tax.owner_name,
        "receipt_number": tax.receipt_number,
        "paid_date": tax.paid_date,
        "total_paid": tax.total_paid,
        "tax_amount": tax.tax_amount,
        "verified": tax.verified
    }



@app.post("/verify/sale-deed")
async def verify_sale_deed(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and parse Sale Deed
    Extracts buyer, seller, property address, price, registration details
    """
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    if not file.filename.endswith(('.pdf', '.jpg', '.jpeg', '.png', '.webp')):
        raise HTTPException(status_code=400, detail="File must be PDF or image")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_ext = file.filename.split('.')[-1]
    file_path = os.path.join(UPLOAD_DIR, f"sale_deed_{timestamp}.{file_ext}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    parser = SaleDeedLayoutLMParser()
    result = parser.parse(file_path)
    
    if not result.get("success"):
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to parse sale deed"))
    
    extracted = result["extracted_data"]
    
    # Parse registration date if present
    reg_date = None
    if extracted.get("registration_date"):
        try:
            reg_date = datetime.strptime(extracted["registration_date"], "%d/%m/%Y").date()
        except:
            try:
                reg_date = datetime.strptime(extracted["registration_date"], "%d-%m-%Y").date()
            except:
                pass
    
    # Store in database
    sale_deed_record = SaleDeed(
        application_id=application_id,
        buyer_name=extracted.get("buyer_name"),
        seller_name=extracted.get("seller_name"),
        property_address=extracted.get("property_address"),
        sale_price=extracted.get("sale_price"),
        registration_number=extracted.get("registration_number"),
        registration_date=reg_date,
        property_area=extracted.get("property_area"),
        aadhar_numbers=extracted.get("aadhar_numbers"),
        extracted_data=extracted,
        file_path=file_path,
        verified=True
    )
    db.add(sale_deed_record)
    db.commit()
    
    return {
        "success": True,
        "application_id": application_id,
        "buyer_name": extracted.get("buyer_name"),
        "seller_name": extracted.get("seller_name"),
        "property_address": extracted.get("property_address"),
        "sale_price": extracted.get("sale_price"),
        "message": "Sale Deed processed successfully"
    }


@app.get("/sale-deed/{application_id}")
async def get_sale_deed(application_id: int, db: Session = Depends(get_db)):
    """Get sale deed for an application"""
    sale_deed = db.query(SaleDeed).filter(SaleDeed.application_id == application_id).first()
    if not sale_deed:
        raise HTTPException(status_code=404, detail="Sale Deed not found")
    
    return {
        "application_id": application_id,
        "buyer_name": sale_deed.buyer_name,
        "seller_name": sale_deed.seller_name,
        "property_address": sale_deed.property_address,
        "sale_price": sale_deed.sale_price,
        "registration_number": sale_deed.registration_number,
        "registration_date": sale_deed.registration_date,
        "property_area": sale_deed.property_area,
        "verified": sale_deed.verified
    }



@app.post("/verify/encumbrance")
async def verify_encumbrance(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and parse Encumbrance Certificate
    Extracts property details and loan/encumbrance history
    """
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    if not file.filename.endswith(('.pdf', '.jpg', '.jpeg', '.png', '.webp')):
        raise HTTPException(status_code=400, detail="File must be PDF or image")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_ext = file.filename.split('.')[-1]
    file_path = os.path.join(UPLOAD_DIR, f"encumbrance_{timestamp}.{file_ext}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    parser = EncumbranceParser()
    result = parser.parse(file_path)
    
    if not result.get("success"):
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to parse encumbrance certificate"))
    
    extracted = result["extracted_data"]
    
    # Parse dates
    period_from = None
    period_to = None
    if extracted.get("period_from"):
        try:
            period_from = datetime.strptime(extracted["period_from"], "%d/%m/%Y").date()
        except:
            try:
                period_from = datetime.strptime(extracted["period_from"], "%d-%m-%Y").date()
            except:
                pass
    if extracted.get("period_to"):
        try:
            period_to = datetime.strptime(extracted["period_to"], "%d/%m/%Y").date()
        except:
            try:
                period_to = datetime.strptime(extracted["period_to"], "%d-%m-%Y").date()
            except:
                pass
    
    # Store in database
    encumbrance_record = EncumbranceCertificate(
        application_id=application_id,
        property_id=extracted.get("property_id"),
        survey_number=extracted.get("survey_number"),
        plot_number=extracted.get("plot_number"),
        extent=extracted.get("extent"),
        period_from=period_from,
        period_to=period_to,
        total_transactions=extracted.get("total_transactions", 0),
        has_encumbrance=extracted.get("has_encumbrance", False),
        summary=extracted.get("summary"),
        transactions=extracted.get("transactions"),
        extracted_data=extracted,
        file_path=file_path,
        verified=True
    )
    db.add(encumbrance_record)
    db.commit()
    
    return {
        "success": True,
        "application_id": application_id,
        "property_id": extracted.get("property_id"),
        "has_encumbrance": extracted.get("has_encumbrance"),
        "total_transactions": extracted.get("total_transactions", 0),
        "summary": extracted.get("summary"),
        "message": "Encumbrance Certificate processed successfully"
    }


@app.get("/encumbrance/{application_id}")
async def get_encumbrance(application_id: int, db: Session = Depends(get_db)):
    """Get encumbrance certificate for an application"""
    encumbrance = db.query(EncumbranceCertificate).filter(EncumbranceCertificate.application_id == application_id).first()
    if not encumbrance:
        raise HTTPException(status_code=404, detail="Encumbrance Certificate not found")
    
    return {
        "application_id": application_id,
        "property_id": encumbrance.property_id,
        "survey_number": encumbrance.survey_number,
        "plot_number": encumbrance.plot_number,
        "extent": encumbrance.extent,
        "period_from": encumbrance.period_from,
        "period_to": encumbrance.period_to,
        "total_transactions": encumbrance.total_transactions,
        "has_encumbrance": encumbrance.has_encumbrance,
        "summary": encumbrance.summary,
        "verified": encumbrance.verified
    }



@app.post("/verify/valuation")
async def verify_valuation(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and parse Valuation Report
    Extracts property value, valuer details, and property information
    """
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    if not file.filename.endswith(('.pdf', '.jpg', '.jpeg', '.png', '.webp')):
        raise HTTPException(status_code=400, detail="File must be PDF or image")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_ext = file.filename.split('.')[-1]
    file_path = os.path.join(UPLOAD_DIR, f"valuation_{timestamp}.{file_ext}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    parser = ValuationParser()
    result = parser.parse(file_path)
    
    if not result.get("success"):
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to parse valuation report"))
    
    extracted = result["extracted_data"]
    
    # Parse valuation date
    valuation_date = None
    if extracted.get("valuation_date"):
        try:
            # Try formats: "21st August 2023", "21 August 2023", "21/08/2023"
            date_str = extracted["valuation_date"]
            # Remove ordinal indicators (st, nd, rd, th)
            date_str = re.sub(r'(\d+)(st|nd|rd|th)', r'\1', date_str)
            valuation_date = datetime.strptime(date_str, "%d %B %Y").date()
        except:
            try:
                valuation_date = datetime.strptime(extracted["valuation_date"], "%d/%m/%Y").date()
            except:
                pass
    
    # Store in database
    valuation_record = ValuationReport(
        application_id=application_id,
        property_address=extracted.get("property_address"),
        valuer_name=extracted.get("valuer_name"),
        valuer_registration=extracted.get("valuer_registration"),
        valuation_date=valuation_date,
        market_value=extracted.get("market_value"),
        distress_value=extracted.get("distress_value"),
        realizable_value=extracted.get("realizable_value"),
        book_value=extracted.get("book_value"),
        owner_name=extracted.get("owner_name"),
        purpose=extracted.get("purpose"),
        land_area=extracted.get("land_area"),
        extracted_data=extracted,
        file_path=file_path,
        verified=True
    )
    db.add(valuation_record)
    db.commit()
    
    return {
        "success": True,
        "application_id": application_id,
        "owner_name": extracted.get("owner_name"),
        "property_address": extracted.get("property_address"),
        "market_value": extracted.get("market_value"),
        "distress_value": extracted.get("distress_value"),
        "valuation_date": extracted.get("valuation_date"),
        "message": "Valuation Report processed successfully"
    }


@app.get("/valuation/{application_id}")
async def get_valuation(application_id: int, db: Session = Depends(get_db)):
    """Get valuation report for an application"""
    valuation = db.query(ValuationReport).filter(ValuationReport.application_id == application_id).first()
    if not valuation:
        raise HTTPException(status_code=404, detail="Valuation Report not found")
    
    return {
        "application_id": application_id,
        "owner_name": valuation.owner_name,
        "property_address": valuation.property_address,
        "valuer_name": valuation.valuer_name,
        "valuation_date": valuation.valuation_date,
        "market_value": valuation.market_value,
        "distress_value": valuation.distress_value,
        "realizable_value": valuation.realizable_value,
        "book_value": valuation.book_value,
        "verified": valuation.verified
    }



@app.post("/verify/gst")
async def verify_gst(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and parse GST Certificate (Form GST REG-06)
    Extracts GSTIN, business name, address, registration details
    """
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    if not file.filename.endswith(('.pdf', '.jpg', '.jpeg', '.png', '.webp')):
        raise HTTPException(status_code=400, detail="File must be PDF or image")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_ext = file.filename.split('.')[-1]
    file_path = os.path.join(UPLOAD_DIR, f"gst_{timestamp}.{file_ext}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    parser = GSTParser()
    result = parser.parse(file_path)
    
    if not result.get("success"):
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to parse GST certificate"))
    
    extracted = result["extracted_data"]
    
    # Parse dates
    def parse_date(date_str):
        if not date_str:
            return None
        try:
            return datetime.strptime(date_str, "%d/%m/%Y").date()
        except:
            try:
                return datetime.strptime(date_str, "%Y-%m-%d").date()
            except:
                return None
    
    # Store in database
    gst_record = GSTCertificate(
        application_id=application_id,
        gstin=extracted.get("gstin"),
        legal_name=extracted.get("legal_name"),
        trade_name=extracted.get("trade_name"),
        constitution=extracted.get("constitution"),
        address=extracted.get("address"),
        date_of_liability=parse_date(extracted.get("date_of_liability")),
        validity_from=parse_date(extracted.get("validity_from")),
        validity_to=parse_date(extracted.get("validity_to")) if extracted.get("validity_to") != "Not Applicable" else None,
        type_of_registration=extracted.get("type_of_registration"),
        jurisdictional_office=extracted.get("jurisdictional_office"),
        date_of_issue=parse_date(extracted.get("date_of_issue")),
        extracted_data=extracted,
        file_path=file_path,
        verified=True
    )
    db.add(gst_record)
    db.commit()
    
    return {
        "success": True,
        "application_id": application_id,
        "gstin": extracted.get("gstin"),
        "legal_name": extracted.get("legal_name"),
        "trade_name": extracted.get("trade_name"),
        "type_of_registration": extracted.get("type_of_registration"),
        "message": "GST Certificate processed successfully"
    }


@app.get("/gst/{application_id}")
async def get_gst(application_id: int, db: Session = Depends(get_db)):
    """Get GST certificate for an application"""
    gst = db.query(GSTCertificate).filter(GSTCertificate.application_id == application_id).first()
    if not gst:
        raise HTTPException(status_code=404, detail="GST Certificate not found")
    
    return {
        "application_id": application_id,
        "gstin": gst.gstin,
        "legal_name": gst.legal_name,
        "trade_name": gst.trade_name,
        "constitution": gst.constitution,
        "address": gst.address,
        "type_of_registration": gst.type_of_registration,
        "date_of_issue": gst.date_of_issue,
        "verified": gst.verified
    }



@app.post("/verify/udyam")
async def verify_udyam(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and parse Udyam Certificate (MSME Registration)
    Extracts business registration details, enterprise type, activity
    """
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    if not file.filename.endswith(('.pdf', '.jpg', '.jpeg', '.png', '.webp')):
        raise HTTPException(status_code=400, detail="File must be PDF or image")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_ext = file.filename.split('.')[-1]
    file_path = os.path.join(UPLOAD_DIR, f"udyam_{timestamp}.{file_ext}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    parser = UdyamParser()
    result = parser.parse(file_path)
    
    if not result.get("success"):
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to parse Udyam certificate"))
    
    extracted = result["extracted_data"]
    
    # Parse dates
    def parse_date(date_str):
        if not date_str:
            return None
        try:
            return datetime.strptime(date_str, "%d/%m/%Y").date()
        except:
            try:
                return datetime.strptime(date_str, "%Y-%m-%d").date()
            except:
                return None
    
    # Store in database
    udyam_record = UdyamCertificate(
        application_id=application_id,
        udyam_number=extracted.get("udyam_number"),
        business_name=extracted.get("business_name"),
        enterprise_type=extracted.get("enterprise_type"),
        pan=extracted.get("pan"),
        registration_date=parse_date(extracted.get("registration_date")),
        address=extracted.get("address"),
        nic_code=extracted.get("nic_code"),
        activity=extracted.get("activity"),
        classification_year=extracted.get("classification_year"),
        classification_date=parse_date(extracted.get("classification_date")),
        extracted_data=extracted,
        file_path=file_path,
        verified=True
    )
    db.add(udyam_record)
    db.commit()
    
    return {
        "success": True,
        "application_id": application_id,
        "udyam_number": extracted.get("udyam_number"),
        "business_name": extracted.get("business_name"),
        "enterprise_type": extracted.get("enterprise_type"),
        "activity": extracted.get("activity"),
        "message": "Udyam Certificate processed successfully"
    }


@app.get("/udyam/{application_id}")
async def get_udyam(application_id: int, db: Session = Depends(get_db)):
    """Get Udyam certificate for an application"""
    udyam = db.query(UdyamCertificate).filter(UdyamCertificate.application_id == application_id).first()
    if not udyam:
        raise HTTPException(status_code=404, detail="Udyam Certificate not found")
    
    return {
        "application_id": application_id,
        "udyam_number": udyam.udyam_number,
        "business_name": udyam.business_name,
        "enterprise_type": udyam.enterprise_type,
        "registration_date": udyam.registration_date,
        "activity": udyam.activity,
        "verified": udyam.verified
    }





@app.post("/verify/shop-establishment")
async def verify_shop_establishment(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_ext = file.filename.split('.')[-1]
    file_path = os.path.join(UPLOAD_DIR, f"shop_est_{timestamp}.{file_ext}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    parser = EstablishmentParser()
    result = parser.parse(file_path)
    
    if not result.get("success"):
        os.remove(file_path)
        raise HTTPException(status_code=400, detail=result.get("error"))
    
    extracted = result["extracted_data"]
    
    # Parse date
    reg_date = None
    if extracted.get("registration_date"):
        try:
            reg_date = datetime.strptime(extracted["registration_date"], "%d/%m/%Y").date()
        except:
            pass
    
    record = ShopEstablishment(
        application_id=application_id,
        registration_number=extracted.get("registration_number"),
        establishment_name=extracted.get("establishment_name"),
        employer_name=extracted.get("employer_name"),
        nature_of_business=extracted.get("nature_of_business"),
        address=extracted.get("address"),
        phone=extracted.get("phone"),
        registration_date=reg_date,
        registration_fee=float(extracted.get("registration_fee")) if extracted.get("registration_fee") else None,
        extracted_data=extracted,
        file_path=file_path,
        verified=True
    )
    db.add(record)
    db.commit()
    
    return {
        "success": True,
        "application_id": application_id,
        "establishment_name": extracted.get("establishment_name"),
        "registration_number": extracted.get("registration_number"),
        "message": "Shop & Establishment Certificate processed successfully"
    }



@app.post("/verify/partnership-deed")
async def verify_partnership_deed(
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload and parse Partnership Deed
    Extracts partners, deed date, firm name
    """
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    if not file.filename.endswith(('.pdf', '.jpg', '.jpeg', '.png', '.webp')):
        raise HTTPException(status_code=400, detail="File must be PDF or image")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_ext = file.filename.split('.')[-1]
    file_path = os.path.join(UPLOAD_DIR, f"partnership_{timestamp}.{file_ext}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    parser = PartnershipReliableParser()
    result = parser.parse(file_path)
    
    if not result.get("success"):
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=result.get("error", "Failed to parse"))
    
    extracted = result["extracted_data"]
    
    # Get first date if multiple
    deed_date = extracted.get("possible_dates", [None])[0] if extracted.get("possible_dates") else None
    
    # Store in database
    record = PartnershipDeed(
        application_id=application_id,
        deed_date=deed_date,
        partners=extracted.get("possible_partners", []),
        firm_name=extracted.get("possible_firm_name"),
        full_text=extracted.get("full_text_for_review", ""),
        extracted_data=extracted,
        file_path=file_path,
        verified=True
    )
    db.add(record)
    
    # Update checklist
    checklist = db.query(Checklist).filter(
        Checklist.application_id == application_id,
        Checklist.document_name == "partnership_deed"
    ).first()
    if checklist:
        checklist.is_uploaded = True
        checklist.is_verified = True
    
    db.commit()
    
    return {
        "success": True,
        "application_id": application_id,
        "partners": extracted.get("possible_partners", []),
        "deed_date": deed_date,
        "firm_name": extracted.get("possible_firm_name"),
        "message": "Partnership Deed processed successfully"
    }


@app.get("/partnership-deed/{application_id}")
async def get_partnership_deed(application_id: int, db: Session = Depends(get_db)):
    """Get Partnership Deed for an application"""
    record = db.query(PartnershipDeed).filter(PartnershipDeed.application_id == application_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Partnership Deed not found")
    
    return {
        "application_id": application_id,
        "deed_date": record.deed_date,
        "partners": record.partners,
        "firm_name": record.firm_name,
        "verified": record.verified,
        "created_at": record.created_at
    }




@app.post("/upload/batch")
async def upload_batch(
    application_id: int,
    files: List[UploadFile],
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """
    Upload multiple files at once.
    Files are stored in customer-specific folder.
    Same customer folder is reused for all uploads.
    """
    
    # Get application and customer details
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail=f"Application {application_id} not found")
    
    # Get or create customer
    customer = db.query(Customer).filter(Customer.application_id == application_id).first()
    customer_name = customer.full_name if customer else application.customer_name
    
    # Ensure customer folder exists (creates once, reused for all uploads)
    customer_folder = storage.ensure_customer_folder(application_id, customer_name)
    print(f"📁 Using customer folder: {customer_folder}")
    
    results = []
    
    for file in files:
        # Save temp file for classification
        temp_path = os.path.join(UPLOAD_DIR, f"temp_{uuid.uuid4().hex}_{file.filename}")
        content = await file.read()
        
        with open(temp_path, "wb") as f:
            f.write(content)
        
        try:
            # Classify document
            classification = classify_document(temp_path, file.filename)
            doc_type = classification["document_type"]
            
            if doc_type == "unknown":
                results.append({
                    "filename": file.filename,
                    "status": "failed",
                    "error": f"Could not classify document. Confidence: {classification['confidence']}",
                })
                continue
            
            # Save to permanent storage (customer folder)
            stored_relative_path = storage.save(
                temp_path, 
                file.filename, 
                application_id, 
                doc_type, 
                customer_name
            )
            
            # Full path for reference
            full_stored_path = os.path.join(BASE_STORAGE_DIR, stored_relative_path)
            
            # Create document record in database
            doc_record = Document(
                application_id=application_id,
                document_type=doc_type,
                file_path=stored_relative_path,  # Store relative path
                verification_status="UPLOADED"
            )
            db.add(doc_record)
            db.commit()
            db.refresh(doc_record)
            
            # Trigger parsing in background
            background_tasks.add_task(
                process_uploaded_document,
                full_stored_path,
                doc_type,
                application_id,
                doc_record.id
            )
            
            results.append({
                "filename": file.filename,
                "status": "queued",
                "document_type": doc_type,
                "document_id": doc_record.id,
                "confidence": classification["confidence"],
                "stored_path": stored_relative_path
            })
            
        except Exception as e:
            results.append({
                "filename": file.filename,
                "status": "failed",
                "error": str(e)
            })
        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    return {
        "application_id": application_id,
        "customer_name": customer_name,
        "customer_folder": customer_folder,
        "total_files": len(files),
        "results": results
    }


@app.get("/customer/folder/{application_id}")
async def get_customer_folder(application_id: int, db: Session = Depends(get_db)):
    """Get the folder path for a customer (useful for debugging)"""
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    customer = db.query(Customer).filter(Customer.application_id == application_id).first()
    customer_name = customer.full_name if customer else application.customer_name
    
    folder_path = get_customer_full_path(application_id, customer_name)
    exists = os.path.exists(folder_path)
    
    return {
        "application_id": application_id,
        "customer_name": customer_name,
        "folder_path": folder_path,
        "exists": exists
    }


@app.get("/customer/files/{application_id}")
async def get_customer_files(application_id: int, db: Session = Depends(get_db)):
    """List all files for a customer (useful for debugging)"""
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    customer = db.query(Customer).filter(Customer.application_id == application_id).first()
    customer_name = customer.full_name if customer else application.customer_name
    
    folder_path = get_customer_full_path(application_id, customer_name)
    
    if not os.path.exists(folder_path):
        return {"files": [], "message": "No files uploaded yet"}
    
    file_list = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, folder_path)
            file_list.append({
                "path": rel_path,
                "size": os.path.getsize(full_path),
                "modified": datetime.fromtimestamp(os.path.getmtime(full_path)).isoformat()
            })
    
    return {
        "application_id": application_id,
        "customer_name": customer_name,
        "folder_path": folder_path,
        "total_files": len(file_list),
        "files": file_list
    }


@app.post("/application/create")
async def create_application(
    customer_name: str,
    customer_phone: str = None,
    customer_email: str = None,
    db: Session = Depends(get_db)
):
    """Create a new application and immediately create customer folder"""
    
    # Create application
    application = Application(
        application_no=f"APP_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        customer_name=customer_name,
        customer_phone=customer_phone,
        customer_email=customer_email,
        status="DRAFT"
    )
    db.add(application)
    db.commit()
    db.refresh(application)
    
    # Create customer record (optional - can be populated later)
    customer = Customer(
        application_id=application.id,
        full_name=customer_name,
        phone=customer_phone,
        email=customer_email
    )
    db.add(customer)
    db.commit()
    
    # Create customer folder immediately
    customer_folder = storage.ensure_customer_folder(application.id, customer_name)
    
    return {
        "application_id": application.id,
        "application_no": application.application_no,
        "customer_name": customer_name,
        "customer_folder": customer_folder,
        "message": "Application created. Customer folder is ready for uploads."
    }




@app.post("/customer/lookup")
async def lookup_or_create_customer(
    phone: str,
    name: str = None,
    db: Session = Depends(get_db)
):
    """
    Find customer by phone number.
    If not found, creates new customer and application.
    
    Returns customer info and application_id for folder storage.
    """
    customer, application, is_new = CustomerService.get_or_create_customer_by_phone(
        db, phone, name
    )
    
    # Create customer folder (will be used for all uploads)
    from storage import storage
    customer_folder = storage.ensure_customer_folder(application.id, customer.full_name)
    
    return {
        "customer_id": customer.id,
        "customer_name": customer.full_name,
        "phone": customer.phone,
        "application_id": application.id,
        "application_no": application.application_no,
        "is_new_customer": is_new,
        "customer_folder": customer_folder,
        "message": "Welcome back!" if not is_new else "New customer created successfully"
    }



@app.post("/verify/{document_type}")
async def verify_document(
    document_type: str,
    application_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload document → Extract text → Store in database
    """
    # Validate document type
    if document_type not in models:
        raise HTTPException(
            status_code=400,
            detail=f"Document type '{document_type}' not supported"
        )
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Check if application exists
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    try:
        # ========== STEP 1: Save temporary file ==========
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = uuid.uuid4().hex[:8]
        temp_filename = f"{timestamp}_{unique_id}_{file.filename}"
        temp_path = os.path.join(UPLOAD_DIR, temp_filename)
        
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # ========== STEP 2: Run OCR and extract text ==========
        result = process_document(temp_path, document_type)
        
        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])
        
        # ========== STEP 3: Parse document for specific tables ==========
        parsed_data = parse_document(document_type, result.get("extracted_data", {}))
        
        # ========== STEP 4: Store in database tables ==========
        
        # 4.1 Store document record
        document = Document(
            application_id=application_id,
            document_type=document_type,
            file_path="s3://bucket/path/to/image.jpg",  # S3 path will be added later
            extracted_data=result.get("extracted_data", {}),
            verification_status="VERIFIED" if result.get("success") else "FAILED"
        )
        db.add(document)
        
        # 4.2 Update customer table if applicable
        if document_type in ["aadhar", "pan", "passport", "driving_license", "voter_id"]:
            customer = db.query(Customer).filter(Customer.application_id == application_id).first()
            if not customer:
                customer = Customer(application_id=application_id)
                db.add(customer)
            
            # Update customer fields based on document type
            if document_type == "aadhar":
                customer.aadhar_number = parsed_data.get("aadhar_number")
                customer.full_name = parsed_data.get("full_name") or customer.full_name
            elif document_type == "pan":
                customer.pan_number = parsed_data.get("pan_number")
                customer.full_name = parsed_data.get("full_name") or customer.full_name
        
        # 4.3 Update checklist
        checklist = db.query(Checklist).filter(
            Checklist.application_id == application_id,
            Checklist.document_name == document_type
        ).first()
        
        if checklist:
            checklist.is_uploaded = True
            checklist.is_verified = result.get("success", False)
        
        # Commit all changes
        db.commit()
        
        # ========== STEP 5: Clean up temp file ==========
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        # ========== STEP 6: Return response ==========
        return {
            "success": True,
            "application_id": application_id,
            "document_type": document_type,
            "extracted_data": result.get("extracted_data", {}),
            "parsed_data": parsed_data,
            "verification_status": "VERIFIED" if result.get("success") else "FAILED",
            "message": f"Document processed and data stored in database"
        }
        
    except Exception as e:
        # Clean up temp file if it exists
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/applications/{application_id}")
async def get_application(application_id: int, db: Session = Depends(get_db)):
    """Get complete application details with all documents"""
    application = db.query(Application).filter(Application.id == application_id).first()
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    
    # Get related data
    customer = db.query(Customer).filter(Customer.application_id == application_id).first()
    documents = db.query(Document).filter(Document.application_id == application_id).all()
    checklist = db.query(Checklist).filter(Checklist.application_id == application_id).all()
    
    return {
        "application": {
            "id": application.id,
            "application_no": application.application_no,
            "customer_name": application.customer_name,
            "loan_type": application.loan_type,
            "loan_amount": application.loan_amount,
            "status": application.status
        },
        "customer": {
            "full_name": customer.full_name if customer else None,
            "pan": customer.pan_number if customer else None,
            "aadhar": customer.aadhar_number if customer else None
        } if customer else None,
        "documents": [
            {
                "type": doc.document_type,
                "status": doc.verification_status,
                "extracted_data": doc.extracted_data
            } for doc in documents
        ],
        "checklist": [
            {
                "document": item.document_name,
                "uploaded": item.is_uploaded,
                "verified": item.is_verified
            } for item in checklist
        ]
    }



 
    

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "loaded_models": list(models.keys()),
        "ocr_loaded": ocr_reader is not None
    }

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting Document Verification API with Database")
    print("="*60)
    print(f"📁 Upload directory: {UPLOAD_DIR}")
    print("\n📚 API Documentation: http://127.0.0.1:8000/docs")
    print("="*60 + "\n")
    
    uvicorn.run(app, host="127.0.0.1", port=8000)
