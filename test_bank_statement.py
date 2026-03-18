
import sys
import json
from parsers.bank_statement_parser import BankStatementParser

if len(sys.argv) < 2:
    print("Usage: python test_bank.py <file_path>")
    print("Supported: PDF, JPG, PNG")
    sys.exit(1)

parser = BankStatementParser()
result = parser.parse_statement(sys.argv[1])
print(json.dumps(result, indent=2))
