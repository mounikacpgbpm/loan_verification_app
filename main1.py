
"""
FastAPI application for Aadhar card verification
YOLO detection + PaddleOCR text extraction
Pure API endpoints - no HTML interface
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
MODEL_PATH = "models/Aadhaar_Card.pt"
UPLOAD_DIR = "uploads"

# Create directories if they don't exist
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Global variables
model = None
ocr_reader = None

# ==================== LIFESPAN ====================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and OCR on startup"""
    global model, ocr_reader
    
    print("="*60)
    print("🚀 STARTING AADHAR VERIFICATION API")
    print("="*60)
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ ERROR: Model not found at {MODEL_PATH}")
        yield
        return
    
    try:
        # Load YOLO model
        print(f"📦 Loading YOLO model...")
        model = YOLO(MODEL_PATH)
        print(f"✅ YOLO loaded! Found {len(model.names)} classes")
        
        # Initialize PaddleOCR
        print("\n📦 Initializing PaddleOCR...")
        ocr_reader = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            show_log=False,
            use_gpu=False
        )
        print("✅ PaddleOCR ready!")
        
    except Exception as e:
        print(f"❌ Startup failed: {e}")
        model = None
        ocr_reader = None
    
    print("\n✅ API is ready! Open http://127.0.0.1:8000/docs")
    print("="*60)
    
    yield
    
    print("\n🔄 Shutting down API...")

# ==================== FASTAPI APP ====================
app = FastAPI(
    title="Aadhar Verification API",
    description="Extract text from Aadhar cards using YOLO + PaddleOCR",
    version="1.0.0",
    lifespan=lifespan
)

# ==================== HELPER FUNCTIONS ====================
def clean_extracted_text(text, field_type):
    """Clean and format extracted text based on field type"""
    if not text:
        return ""
    
    text = text.strip().upper()
    
    if field_type == "Aadhaar_Number":
        digits = re.sub(r'[^0-9]', '', text)
        if len(digits) == 12:
            return f"{digits[:4]} {digits[4:8]} {digits[8:12]}"
        return digits
    
    elif field_type == "Aadhaar_DOB":
        date_pattern = r'\d{2}[/-]\d{2}[/-]\d{4}'
        match = re.search(date_pattern, text)
        return match.group() if match else text
    
    elif field_type == "Aadhaar_Gender":
        if 'FEMALE' in text or text.startswith('F'):
            return "FEMALE"
        elif 'MALE' in text or text.startswith('M'):
            return "MALE"
        return text
    
    elif field_type == "Aadhaar_Name":
        return text.title()
    
    return text

def process_image(image_path):
    """Process single image and extract text"""
    if not model or not ocr_reader:
        return {"error": "Model or OCR not loaded"}
    
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Could not read image"}
        
        # Run YOLO detection
        results = model(img)
        
        # Extract text from each detection
        extracted_data = {}
        detections = []
        
        if len(results[0].boxes) > 0:
            for box in results[0].boxes:
                class_id = int(box.cls)
                class_name = results[0].names[class_id]
                confidence = float(box.conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Crop the detected region
                cropped = img[y1:y2, x1:x2]
                
                # Save temporarily
                temp_path = os.path.join(UPLOAD_DIR, f"temp_{datetime.now().timestamp()}.jpg")
                cv2.imwrite(temp_path, cropped)
                
                # Run PaddleOCR
                ocr_result = ocr_reader.ocr(temp_path, cls=False)
                
                # Extract text
                extracted_text = ""
                if ocr_result and ocr_result[0]:
                    texts = [line[1][0] for line in ocr_result[0]]
                    extracted_text = ' '.join(texts)
                    extracted_text = clean_extracted_text(extracted_text, class_name)
                
                # Clean up temp file
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                
                # Map to standardized fields
                field_mapping = {
                    "Aadhaar_Number": "aadhaar_number",
                    "Aadhaar_Name": "name",
                    "Aadhaar_DOB": "dob",
                    "Aadhaar_Gender": "gender",
                    "Aadhaar_Address": "address"
                }
                
                if class_name in field_mapping:
                    extracted_data[field_mapping[class_name]] = extracted_text
                
                detections.append({
                    "field": class_name,
                    "confidence": round(confidence, 3),
                    "text": extracted_text if extracted_text else "Not detected"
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
    """Root endpoint - API information"""
    return {
        "name": "Aadhar Verification API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": model is not None,
        "ocr_loaded": ocr_reader is not None,
        "endpoints": {
            "GET /": "This information",
            "GET /health": "Health check",
            "POST /verify": "Upload Aadhar image for verification",
            "GET /docs": "Swagger documentation"
        }
    }

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": model is not None,
        "ocr_loaded": ocr_reader is not None,
        "model_classes": list(model.names.values()) if model else []
    }

@app.post("/verify")
async def verify_aadhar(file: UploadFile = File(...)):
    """
    Upload Aadhar image and get extracted text
    
    Returns JSON with:
    - extracted_data: Structured fields (aadhaar_number, name, dob, gender, address)
    - detections: Raw detection results with confidence scores
    """
    if not model or not ocr_reader:
        raise HTTPException(status_code=503, detail="Model or OCR not loaded")
    
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Save uploaded file temporarily
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(UPLOAD_DIR, f"{timestamp}_{file.filename}")
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process the image
        result = process_image(file_path)
        
        # Add metadata
        result["filename"] = file.filename
        result["timestamp"] = timestamp
        
        # Clean up
        if os.path.exists(file_path):
            os.remove(file_path)
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ==================== RUN ====================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting Aadhar Verification API Server")
    print("="*60)
    print(f"📁 Model path: {MODEL_PATH}")
    print(f"📁 Upload directory: {UPLOAD_DIR}")
    print("\n📚 API Documentation: http://127.0.0.1:8000/docs")
    print("📊 Alternative docs: http://127.0.0.1:8000/redoc")
    print("="*60 + "\n")
    
    uvicorn.run(app, host="127.0.0.1", port=8000)
