import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
Path("data").mkdir(exist_ok=True)

n_legit, n_fraud, n_feat = 20000, 400, 10

legit = RNG.normal(0, 1, size=(n_legit, n_feat))
fraud = RNG.normal(2.0, 2.5, size=(n_fraud, n_feat))

cols = [f"V{i}" for i in range(n_feat)]

pd.DataFrame(legit, columns=cols).to_csv("data/transactions.csv", index=False)
pd.DataFrame(fraud, columns=cols).to_csv("data/fraud_cases.csv", index=False)

print(f"wrote {n_legit:,} legit + {n_fraud:,} fraud rows to data/")