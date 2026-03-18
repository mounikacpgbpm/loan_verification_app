
"""
Bank Statement Parser - Handles PDF, JPG, PNG
"""
import os
import re
import tempfile
from PIL import Image
import numpy as np
from paddleocr import PaddleOCR
from typing import Dict, Any
from pdf2image import convert_from_path

class BankStatementParser:
    def __init__(self):
        """Initialize PaddleOCR"""
        print("📦 Initializing PaddleOCR for bank statements...")
        self.ocr = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            show_log=False,
            use_gpu=False
        )
        print("✅ PaddleOCR initialized")
        
        # Set poppler path explicitly
        self.poppler_path = r"C:\Users\mouni\Downloads\Release-25.12.0-0\poppler-25.12.0\Library\bin"
        
        # Enhanced bank patterns for better matching
        self.bank_patterns = {
            'Global Trust Bank': r'GLOBAL TRUST BANK|GLOBAL TRUST|GLOBAL\s+TRUST',
            'SBI': r'SBI|STATE BANK|STATE BANK OF INDIA',
            'HDFC': r'HDFC',
            'ICICI': r'ICICI',
            'AXIS': r'AXIS',
            'KOTAK': r'KOTAK',
            'PNB': r'PUNJAB NATIONAL BANK|PNB',
            'CANARA': r'CANARA',
            'BOB': r'BANK OF BARODA|BOB',
        }
    
    def parse_statement(self, file_path: str) -> Dict[str, Any]:
        """
        Parse bank statement - works with PDF, JPG, PNG
        """
        try:
            print(f"🔍 Processing: {file_path}")
            image_paths = []
            
            # Handle PDF files
            if file_path.lower().endswith('.pdf'):
                print("📄 PDF detected, converting to images...")
                # Convert all pages to images using explicit poppler path
                images = convert_from_path(
                    file_path, 
                    dpi=200,
                    poppler_path=self.poppler_path
                )
                print(f"✅ Converted {len(images)} pages to images")
                
                # Save each page as temp image
                for i, image in enumerate(images):
                    temp_path = tempfile.NamedTemporaryFile(suffix=f'_page_{i+1}.jpg', delete=False).name
                    image.save(temp_path, 'JPEG')
                    image_paths.append(temp_path)
            else:
                # JPG/PNG directly
                image_paths = [file_path]
            
            # Process each page
            all_text = ""
            all_amounts = []
            all_dates = []
            
            for img_path in image_paths:
                print(f"  📄 Processing page...")
                # Run OCR
                result = self.ocr.ocr(img_path, cls=True)
                
                # Extract text from this page
                if result and result[0]:
                    for line in result[0]:
                        text = line[1][0]
                        all_text += text + "\n"
                        
                        # Find amounts in this line
                        amounts = re.findall(r'[\d,]+\.\d{2}', text)
                        all_amounts.extend(amounts)
                        
                        # Find dates in this line
                        dates = re.findall(r'\d{2}[/-]\d{2}[/-]\d{2,4}', text)
                        all_dates.extend(dates)
                
                # Clean up temp file if it was from PDF
                if file_path.lower().endswith('.pdf') and os.path.exists(img_path):
                    os.unlink(img_path)
            
            print(f"✅ Total text extracted: {len(all_text)} chars")
            print(f"✅ Found {len(all_amounts)} amounts, {len(all_dates)} dates")
            
            # Extract information with enhanced patterns
            info = self._extract_info(all_text, all_amounts, all_dates)
            
            # Print first 500 chars for debugging
            print("\n📝 First 500 chars of extracted text:")
            print("-" * 50)
            print(all_text[:500])
            print("-" * 50)
            
            return {
                "success": True,
                "file_type": os.path.splitext(file_path)[1].lower(),
                "pages_processed": len(image_paths),
                "account_info": {
                    "account_number": info.get("account_number"),
                    "ifsc": info.get("ifsc"),
                    "bank_name": info.get("bank_name")
                },
                "metrics": {
                    "amounts_found": len(all_amounts),
                    "dates_found": len(all_dates),
                    "sample_amounts": all_amounts[:5],
                    "sample_dates": all_dates[:5]
                },
                "summary": self._generate_summary(info, len(all_amounts))
            }
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"success": False, "error": str(e)}
    
    def _extract_info(self, text: str, amounts: list, dates: list) -> Dict:
        """Extract information using enhanced regex patterns"""
        info = {
            "account_number": None,
            "ifsc": None,
            "bank_name": None
        }
        
        # Enhanced account number patterns - look for masked as well
        account_patterns = [
            r'Account\s*(?:No|Number)[:.]?\s*(?:\*+\s*)?(\d{4,10})',  # Handles ******** 7890
            r'A/c\s*(?:No|Number)[:.]?\s*(?:\*+\s*)?(\d{4,10})',
            r'Acc(?:ount)?\s*[#:.]?\s*(?:\*+\s*)?(\d{4,10})',
            r'(\d{11,16})'  # Full number
        ]
        
        for pattern in account_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                info["account_number"] = match.group(1)
                break
        
        # Enhanced IFSC pattern
        ifsc_match = re.search(r'[A-Z]{4}0[A-Z0-9]{6}', text)
        if ifsc_match:
            info["ifsc"] = ifsc_match.group()
        
        # Enhanced bank name detection with better patterns
        bank_name = None
        highest_confidence = 0
        
        # First try: Look for exact bank names near the top
        lines = text.split('\n')
        for i, line in enumerate(lines[:20]):  # Check first 20 lines
            line_upper = line.upper()
            
            # Check each bank pattern
            for bank, pattern in self.bank_patterns.items():
                if re.search(pattern, line_upper):
                    # Found potential bank name
                    confidence = 0.8
                    if i < 5:  # Higher confidence if near top
                        confidence = 1.0
                    if any(word in line_upper for word in ['BANK', 'TRUST', 'FINANCIAL']):
                        confidence += 0.1
                    
                    if confidence > highest_confidence:
                        highest_confidence = confidence
                        bank_name = bank
        
        info["bank_name"] = bank_name
        
        # Debug output
        if bank_name:
            print(f"✅ Found bank name: {bank_name} (confidence: {highest_confidence})")
        else:
            print("❌ No bank name found in text")
        
        return info
    
    def _generate_summary(self, info: Dict, amount_count: int) -> str:
        """Generate summary"""
        summary = []
        
        if info.get("account_number"):
            summary.append(f"✅ Account: ...{info['account_number'][-4:]}")
        else:
            summary.append("❌ No account number")
        
        if info.get("ifsc"):
            summary.append(f"✅ IFSC: {info['ifsc']}")
        
        if info.get("bank_name"):
            summary.append(f"🏦 {info['bank_name']}")
        else:
            summary.append("❌ No bank name")
        
        summary.append(f"💰 {amount_count} transactions")
        
        return " | ".join(summary)
