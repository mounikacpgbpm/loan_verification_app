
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
        
        # Bank patterns
        self.bank_patterns = {
            'sbi': r'SBI|STATE BANK|STATE BANK OF INDIA',
            'hdfc': r'HDFC',
            'icici': r'ICICI',
            'axis': r'AXIS',
            'kotak': r'KOTAK',
            'pnb': r'PUNJAB NATIONAL BANK|PNB',
            'canara': r'CANARA',
            'bob': r'BANK OF BARODA|BOB',
        }
    
    def parse_statement(self, file_path: str) -> Dict[str, Any]:
        """
        Parse bank statement - works with PDF, JPG, PNG
        """
        try:
            print(f"🔍 Processing: {file_path}")
            
            # Handle PDF files
            if file_path.lower().endswith('.pdf'):
                print("📄 PDF detected, converting first page to image...")
                images = convert_from_path(file_path, dpi=200, first_page=1, last_page=1)
                if not images:
                    return {"success": False, "error": "Could not convert PDF"}
                
                # Save temporary image
                with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
                    images[0].save(tmp_file.name, 'JPEG')
                    image_path = tmp_file.name
                print(f"✅ PDF converted to image")
            else:
                # JPG/PNG directly
                image_path = file_path
            
            # Run OCR
            result = self.ocr.ocr(image_path, cls=True)
            
            # Clean up temp file if it was PDF
            if file_path.lower().endswith('.pdf') and os.path.exists(image_path):
                os.unlink(image_path)
            
            # Extract text
            full_text = ""
            if result and result[0]:
                for line in result[0]:
                    text = line[1][0]
                    full_text += text + "\n"
            
            print(f"✅ Extracted {len(full_text)} characters")
            
            # Extract information
            info = self._extract_info(full_text)
            
            return {
                "success": True,
                "file_type": os.path.splitext(file_path)[1].lower(),
                "account_info": {
                    "account_number": info.get("account_number"),
                    "ifsc": info.get("ifsc"),
                    "bank_name": info.get("bank_name")
                },
                "metrics": {
                    "amounts_found": len(info.get("amounts", [])),
                    "dates_found": len(info.get("dates", []))
                },
                "summary": self._generate_summary(info)
            }
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"success": False, "error": str(e)}
    
    def _extract_info(self, text: str) -> Dict:
        """Extract information using regex"""
        info = {
            "account_number": None,
            "ifsc": None,
            "bank_name": None,
            "amounts": [],
            "dates": []
        }
        
        # Account number patterns
        account_patterns = [
            r'Account\s*(?:No|Number)[:.]?\s*(\d{9,18})',
            r'A/c\s*(?:No|Number)[:.]?\s*(\d{9,18})',
            r'(\d{11,16})'
        ]
        for pattern in account_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                info["account_number"] = match.group(1)
                break
        
        # IFSC code
        ifsc_match = re.search(r'[A-Z]{4}0[A-Z0-9]{6}', text)
        if ifsc_match:
            info["ifsc"] = ifsc_match.group()
        
        # Bank name
        for bank, pattern in self.bank_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                info["bank_name"] = bank.upper()
                break
        
        # Find all amounts
        amounts = re.findall(r'[\d,]+\.\d{2}', text)
        info["amounts"] = [float(a.replace(',', '')) for a in amounts[:10]]
        
        # Find all dates
        info["dates"] = re.findall(r'\d{2}[/-]\d{2}[/-]\d{2,4}', text)[:10]
        
        return info
    
    def _generate_summary(self, info: Dict) -> str:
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
        
        if info.get("amounts"):
            summary.append(f"💰 {len(info['amounts'])} transactions")
        
        if info.get("dates"):
            summary.append(f"📅 {len(info['dates'])} dates")
        
        return " | ".join(summary)
