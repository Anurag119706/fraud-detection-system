import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)
from config import THRESHOLD_GRID


def tune_threshold(y_true, proba):
    """Pick threshold maximizing F1 on out-of-fold probabilities."""
    best = max(
        THRESHOLD_GRID,
        key = lambda t: f1_score(y_true, (proba >= t).astype(int), zero_division=0)
    )
    return best


def report(y_true, proba, threshold, tag, ax_pr, ax_cm):
    preds = (proba >= threshold).astype(int)
    print(f"\n=== {tag} | threshold={threshold:.2f} ===")
    print(f"precision={precision_score(y_true, preds, zero_division=0):.4f}  "
          f"recall={recall_score(y_true, preds, zero_division=0):.4f}  "
          f"f1={f1_score(y_true, preds, zero_division=0):.4f}  "
          f"PR-AUC={average_precision_score(y_true, proba):.4f}")
    print(classification_report(y_true, preds, digits=4, zero_division=0))

    prec, rec, _ = precision_recall_curve(y_true, proba)
    ax_pr.plot(rec, prec, label=f"{tag} (AP={average_precision_score(y_true, proba):.3f})")
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    ax_pr.legend(); ax_pr.grid(alpha=0.3)

    ConfusionMatrixDisplay(confusion_matrix(y_true, preds)).plot(ax=ax_cm)
    ax_cm.set_title(f"{tag} @ t={threshold:.2f}")