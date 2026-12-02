from pathlib import Path

RANDOM_STATE = 42

DATA_DIR = Path(__file__).resolve().parent / "data"
TXN_FILE = DATA_DIR / "transactions.csv"
FRAUD_FILE = DATA_DIR / "fraud_cases.csv"

TARGET = "Class"
TEST_SIZE = 0.2
THRESHOLD_GRID = [i / 100 for i in range(5, 96)]