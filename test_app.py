
from database import SessionLocal, Application
from datetime import datetime

# Create database session
db = SessionLocal()

try:
    # Create a test application
    test_app = Application(
        application_no=f"APP{datetime.now().strftime('%Y%m%d%H%M%S')}",
        customer_name="Test Customer",
        customer_phone="9876543210",
        customer_email="test@example.com",
        loan_type="Individual",
        loan_amount=500000,
        status="DRAFT"
    )
    
    # Add to database
    db.add(test_app)
    db.commit()
    db.refresh(test_app)
    
    print(f"✅ Test application created!")
    print(f"   Application ID: {test_app.id}")
    print(f"   Application No: {test_app.application_no}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    db.rollback()
finally:
    db.close()
