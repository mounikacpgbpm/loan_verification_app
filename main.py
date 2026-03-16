
"""
Complete Document Verification API
Handles: Aadhar, PAN, Driving License, Passport, Voter ID
"""
import os
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from fastapi import FastAPI, File, UploadFile, HTTPException
from contextlib import asynccontextmanager
from ultralytics import YOLO
from paddleocr import PaddleOCR
import cv2
import numpy as np
import uvicorn
import re
from datetime import datetime
import shutil

# ==================== CONFIGURATION ====================
UPLOAD_DIR = "uploads"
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

# Field mappings for each document type
FIELD_MAPPINGS = {
    "aadhar": {
        "Aadhaar_Number": "aadhaar_number",
        "Aadhaar_Name": "name",
        "Aadhaar_DOB": "dob",
        "Aadhaar_Gender": "gender",
        "Aadhaar_Address": "address"
    },
    "pan": {
        "PAN": "pan_number",
        "Name": "name",
        "Father's Name": "father_name",
        "DOB": "dob"
    },
    "driving_license": {
        "DL No": "license_number",
        "Name": "name",
        "DOB": "dob",
        "Address": "address",
        "Blood Group": "blood_group",
        "RTO": "rto",
        "State": "state",
        "Vehicle Type": "vehicle_type"
    },
    "passport": {
        "Name": "name",
        "DOB": "dob",
        "Gender": "gender",
        "Nationality": "nationality",
        "Passport No": "passport_number",
        "Date of Issue": "date_of_issue",
        "Date of Expiry": "date_of_expiry",
        "Place of Issue": "place_of_issue"
    },
    "voter_id": {
        "Voter ID": "voter_id_number",
        "Name": "name",
        "Age": "age",
        "DOB": "dob",
        "Address": "address",
        "Father": "father_name"
    }
}

# ==================== LIFESPAN ====================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all models on startup"""
    global models, ocr_reader
    
    print("="*60)
    print("🚀 STARTING DOCUMENT VERIFICATION API")
    print("="*60)
    
    # Load YOLO models
    for doc_type, path in MODEL_PATHS.items():
        if os.path.exists(path):
            print(f"📦 Loading {doc_type} model...")
            try:
                models[doc_type] = YOLO(path)
                print(f"   ✅ Loaded with {len(models[doc_type].names)} classes")
                print(f"   📋 Classes: {list(models[doc_type].names.values())}")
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
    title="Document Verification API",
    description="Verify Indian documents: Aadhar, PAN, Driving License, Passport, Voter ID",
    version="2.0.0",
    lifespan=lifespan
)

# ==================== HELPER FUNCTIONS ====================
def clean_extracted_text(text, field_type):
    """Clean and format extracted text based on field type"""
    if not text:
        return ""
    
    text = text.strip().upper()
    
    if field_type in ["Aadhaar_Number", "PAN", "DL No", "Passport No", "Voter ID"]:
        # Remove special characters for ID numbers
        return re.sub(r'[^A-Z0-9]', '', text)
    
    elif field_type in ["DOB", "Date of Issue", "Date of Expiry"]:
        # Look for date pattern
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
    """Process document and extract text"""
    if doc_type not in models:
        return {"error": f"Model for {doc_type} not loaded"}
    
    if not ocr_reader:
        return {"error": "OCR not loaded"}
    
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Could not read image"}
        
        # Run YOLO detection
        results = models[doc_type](img)
        
        extracted_data = {}
        detections = []
        field_map = FIELD_MAPPINGS.get(doc_type, {})
        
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
                
                # Clean up temp file
                if os.path.exists(temp_crop):
                    os.remove(temp_crop)
                
                # Map to standardized field names
                if class_name in field_map:
                    extracted_data[field_map[class_name]] = text
                
                detections.append({
                    "field": class_name,
                    "confidence": round(confidence, 3),
                    "text": text
                })
        
        return {
            "success": True,
            "document_type": doc_type,
            "extracted_data": extracted_data,
            "detections": detections,
            "total_fields": len(detections)
        }
        
    except Exception as e:
        return {"error": str(e)}

# ==================== API ENDPOINTS ====================
@app.get("/")
async def root():
    """Root endpoint - API information"""
    return {
        "name": "Document Verification API",
        "version": "2.0.0",
        "status": "running",
        "loaded_models": list(models.keys()),
        "endpoints": {
            "GET /": "This information",
            "GET /health": "Health check",
            "POST /verify/{document_type}": "Verify document (aadhar/pan/driving_license/passport/voter_id)",
            "GET /models": "List available models"
        }
    }

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "loaded_models": list(models.keys()),
        "ocr_loaded": ocr_reader is not None
    }

@app.get("/models")
async def list_models():
    """List all available models and their classes"""
    model_info = {}
    for doc_type, model in models.items():
        model_info[doc_type] = {
            "classes": list(model.names.values()),
            "num_classes": len(model.names)
        }
    return model_info

@app.post("/verify/{document_type}")
async def verify_document(
    document_type: str,
    file: UploadFile = File(...)
):
    """
    Verify any supported document
    
    Document types:
    - aadhar: Aadhar Card
    - pan: PAN Card
    - driving_license: Driving License
    - passport: Passport
    - voter_id: Voter ID
    """
    if document_type not in models:
        raise HTTPException(
            status_code=400,
            detail=f"Document type '{document_type}' not supported. Supported: {list(models.keys())}"
        )
    
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Save uploaded file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(UPLOAD_DIR, f"{timestamp}_{file.filename}")
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process document
        result = process_document(file_path, document_type)
        result["filename"] = file.filename
        result["timestamp"] = timestamp
        
        # Clean up
        if os.path.exists(file_path):
            os.remove(file_path)
        
        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==================== RUN ====================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting Document Verification API Server")
    print("="*60)
    print(f"📁 Upload directory: {UPLOAD_DIR}")
    print("\n📚 API Documentation: http://127.0.0.1:8000/docs")
    print("📊 Available endpoints:")
    for doc_type in MODEL_PATHS.keys():
        print(f"   POST /verify/{doc_type}")
    print("="*60 + "\n")
    
    uvicorn.run(app, host="127.0.0.1", port=8000)
