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
    a_train, a_test, _ = fit_anomaly(X_train, y_train, X_test)
    _, oof_comb, test_comb = fit_rf(X_train, y_train, X_test, a_train, a_test)
    t_comb = tune_threshold(y_train, oof_comb)

    # --- evaluate and plot ---
    fig = plt.figure(figsize=(16,9))
    gs = fig.add_gridspec(2,4)
    ax_pr = fig.add_subplot(gs[0, :])
    cms = [fig.add_subplot(gs[1, i]) for i in range(4)]

    report(y_train, oof_base, t_base, "RF baseline (OOF)", ax_pr, cms[0])
    report(y_test, test_base, t_base, "RF baseline (test)", ax_pr, cms[1])
    report(y_train, oof_comb, t_comb, "RF + Anomaly (OOF)", ax_pr, cms[2])
    report(y_test, test_comb, t_comb, "RF + Anomaly (test)", ax_pr, cms[3])
    plt.tight_layout()
    plt.savefig("fraud_results.png", dpi=120)
    print("\nSaved fraud_results.png")


if __name__ == "__main__":
    main()