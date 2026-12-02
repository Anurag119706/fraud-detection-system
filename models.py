import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from config import RANDOM_STATE


def fit_anomaly(X_train, y_train, X_test):
    """Isolation forest -> continuous anomaly score (higher = more anomalous).

    Train scores are out-of-fold, so no row is scored by a model fit on it.
    Labels are used only to stratify the folds, never to fit the forest.
    """
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    train = np.zeros(len(X_train))
    for tr, va in cv.split(X_train, y_train):
        iso = IsolationForest(
            n_estimators=200, contamination="auto",
            random_state=RANDOM_STATE, n_jobs=-1
        ).fit(X_train.iloc[tr])
        train[va] = -iso.score_samples(X_train.iloc[va])

    iso = IsolationForest(
        n_estimators=200, contamination="auto",
        random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_train)
    test = -iso.score_samples(X_test)
    return train, test, iso


def fit_rf(X_train, y_train, X_test, anom_train=None, anom_test=None):
    """Random Forest; optionally append anomaly score as a feature."""
    if anom_train is not None:
        X_train = np.column_stack([X_train, anom_train])
        X_test = np.column_stack([X_test, anom_test])

    clf = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_train, y_train)

    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(
        clf, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    test = clf.predict_proba(X_test)[:, 1]
    return clf, oof, test