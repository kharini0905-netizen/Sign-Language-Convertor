"""Train the sign classifier on the recorded landmarks (no pandas needed)."""
import argparse
import csv
import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/landmarks.csv")
    ap.add_argument("--out", default="model.pkl")
    args = ap.parse_args()

    if not os.path.exists(args.data):
        raise SystemExit("No data file yet. Run collect_data.py and record some signs first.")

    labels, rows = [], []
    with open(args.data, newline="") as f:
        for r in csv.reader(f):
            if r:
                labels.append(r[0])
                rows.append(r[1:])

    X = np.array(rows, dtype=np.float32)
    y = np.array(labels)
    if len(set(y)) < 2:
        raise SystemExit("Need at least 2 different labels. Record more signs first.")

    hands = X.shape[1] // 63
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    clf.fit(X_tr, y_tr)

    pred = clf.predict(X_te)
    print(f"Test accuracy: {accuracy_score(y_te, pred):.3f}\n")
    print(classification_report(y_te, pred, zero_division=0))

    joblib.dump({"model": clf, "hands": hands}, args.out)
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()