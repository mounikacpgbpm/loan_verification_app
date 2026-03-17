
from database import SessionLocal
from sqlalchemy import text

try:
    # Create database session
    db = SessionLocal()
    
    # Test query
    result = db.execute(text("SELECT 1")).scalar()
    print(f"✅ Database connection successful! Result: {result}")
    
    # Show available tables
    tables = db.execute(text("""
        SELECT table_name 
        FROM information_schema.tables 
        WHERE table_schema = 'public'
    """)).fetchall()
    
    print("\n📋 Tables in database:")
    for table in tables:
        count = db.execute(text(f"SELECT COUNT(*) FROM {table[0]}")).scalar()
        print(f"   - {table[0]}: {count} records")
    
    db.close()
    
except Exception as e:
    print(f"❌ Connection failed: {e}")


