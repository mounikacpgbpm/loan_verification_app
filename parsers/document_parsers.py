"""
Document parsers to map OCR output to database fields
"""

def parse_aadhar(extracted_data):
    """Parse Aadhar card data for customers table"""
    return {
        "aadhar_number": extracted_data.get("Aadhaar_Number", ""),
        "full_name": extracted_data.get("Aadhaar_Name", ""),
        "dob": extracted_data.get("Aadhaar_DOB", ""),
        "gender": extracted_data.get("Aadhaar_Gender", ""),
        "address": extracted_data.get("Aadhaar_Address", "")
    }

def parse_pan(extracted_data):
    """Parse PAN card data for customers table"""
    return {
        "pan_number": extracted_data.get("PAN", "") or extracted_data.get("pan_number", ""),
        "full_name": extracted_data.get("Name", ""),
        "father_name": extracted_data.get("Father's Name", "")
    }

PARSER_MAP = {
    "aadhar": parse_aadhar,
    "pan": parse_pan
}

def parse_document(document_type, extracted_data):
    """Generic parser that calls the appropriate specific parser"""
    parser = PARSER_MAP.get(document_type)
    if parser:
        return parser(extracted_data)
    return {}
