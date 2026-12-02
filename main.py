import matplotlib
matplotlib.use("Agg")  # safe for headless/CI; harmless when interactive
import matplotlib.pyplot as plt
from data_loader import load_and_label, split
from models import fit_anomaly, fit_rf
from evaluate import tune_threshold, report


def main():
    df = load_and_label()
    X_train, X_test, y_train, y_test = split(df)

    # --- baseline: RF alone ---
    _, oof_base, test_base = fit_rf(X_train, y_train, X_test)
    t_base = tune_threshold(y_train, oof_base)

    # --- combined: RF + anomaly-score feature ---
    a_train, a_test, _ = fit_anomaly(X_train, X_test)
    _, oof_comb, test_comb = fit_rf(X_train, y_train, X_test, a_train, a_test)
    t_comb = tune_threshold(y_train, oof_comb)

    # --- evaluate and plot ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    report(y_train, oof_base, t_base, "RF baseline (OOF)", axes[0, 0], axes[1, 0])
    report(y_test, test_base, t_base, "RF baseline (test)", axes[0, 0], axes[1, 0])
    report(y_train, oof_comb, t_comb, "RF + Anomaly (OOF)", axes[0, 1], axes[1, 1])
    report(y_test, test_comb, t_comb, "RF + Anomaly (test)", axes[0, 1], axes[1, 1])
    plt.tight_layout()
    plt.savefig("fraud_results.png", dpi=120)
    print("\nSaved fraud_results.png")


if __name__ == "__main__":
    main()