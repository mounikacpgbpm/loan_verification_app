from parsers.bank_statement_parser import BankStatementParser

"""
Complete Document Verification API with Database Storage
Handles: Aadhar, PAN, Driving License, Passport, Voter ID
Stores extracted data in PostgreSQL
"""
import os
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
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
