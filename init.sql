
-- Create tables for loan application system

-- 1. APPLICATIONS TABLE
CREATE TABLE IF NOT EXISTS applications (
    id SERIAL PRIMARY KEY,
    application_no VARCHAR(50) UNIQUE,
    customer_name VARCHAR(100) NOT NULL,
    customer_phone VARCHAR(20),
    customer_email VARCHAR(100),
    loan_type VARCHAR(50),
    loan_amount DECIMAL(15,2),
    application_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    status VARCHAR(20) DEFAULT 'DRAFT',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. CUSTOMERS TABLE (KYC data)
CREATE TABLE IF NOT EXISTS customers (
    id SERIAL PRIMARY KEY,
    application_id INT REFERENCES applications(id),
    full_name VARCHAR(100),
    phone VARCHAR(20),
    email VARCHAR(100),
    pan_number VARCHAR(10),
    aadhar_number VARCHAR(12),
    driving_license VARCHAR(20),
    passport_number VARCHAR(20),
    voter_id VARCHAR(20),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 3. DOCUMENTS TABLE
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    application_id INT REFERENCES applications(id),
    document_type VARCHAR(50),
    file_path VARCHAR(500),
    extracted_data JSONB,
    verification_status VARCHAR(20) DEFAULT 'PENDING',
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 4. INCOME DETAILS
CREATE TABLE IF NOT EXISTS income_details (
    id SERIAL PRIMARY KEY,
    application_id INT REFERENCES applications(id),
    income_type VARCHAR(20),
    monthly_income DECIMAL(15,2),
    annual_income DECIMAL(15,2),
    employer_name VARCHAR(200),
    business_name VARCHAR(200),
    gst_number VARCHAR(20),
    verified BOOLEAN DEFAULT FALSE
);

-- 5. EXISTING LOANS (Debt profile)
CREATE TABLE IF NOT EXISTS existing_loans (
    id SERIAL PRIMARY KEY,
    application_id INT REFERENCES applications(id),
    lender_name VARCHAR(200),
    loan_amount DECIMAL(15,2),
    outstanding_amount DECIMAL(15,2),
    emi_amount DECIMAL(15,2),
    verified BOOLEAN DEFAULT FALSE
);

-- 6. CHECKLIST TABLE
CREATE TABLE IF NOT EXISTS checklist (
    id SERIAL PRIMARY KEY,
    application_id INT REFERENCES applications(id),
    document_name VARCHAR(100),
    category VARCHAR(50),
    is_mandatory BOOLEAN DEFAULT TRUE,
    is_uploaded BOOLEAN DEFAULT FALSE,
    is_verified BOOLEAN DEFAULT FALSE
);

-- Create indexes for better performance
CREATE INDEX idx_applications_status ON applications(status);
CREATE INDEX idx_documents_application ON documents(application_id);
CREATE INDEX idx_documents_type ON documents(document_type);
CREATE INDEX idx_customers_pan ON customers(pan_number);
