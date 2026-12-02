import pandas as pd
from sklearn.model_selection import train_test_split
from config import TXN_FILE, FRAUD_FILE, TARGET, TEST_SIZE, RANDOM_STATE


def load_and_label() -> pd.DataFrame:
    """Reconstruct a single labeled set from separate files."""
    txns = pd.read_csv(TXN_FILE)
    fraud = pd.read_csv(FRAUD_FILE)

    txns[TARGET] = 0
    fraud[TARGET] = 1

    df = pd.concat([txns, fraud], ignore_index=True)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != TARGET])

    print(f"Loaded {len(df):,} rows | fraud={df[TARGET].sum():,} "
          f"({df[TARGET].mean():.4%})")
    return df


def split(df: pd.DataFrame):
    X = df.drop(columns=[TARGET])
    y = df[TARGET].values
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )