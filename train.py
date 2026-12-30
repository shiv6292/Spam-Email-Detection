"""Train and evaluate spam classifiers (TF-IDF + Naive Bayes / Logistic Regression / Linear SVM).

Usage:
    python train.py --data emails.csv
Outputs:
    spam_model.joblib      best model (a full sklearn Pipeline)
    metrics.json           test-set metrics for every model
    confusion_matrix.png   confusion matrix of the best model
    top_features.png       words most indicative of spam / ham
"""
import argparse
import json
import re

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
NUM_RE = re.compile(r"\d+")


def clean_text(text: str) -> str:
    """Light normalisation that keeps spam signals (URLs, money, digits) as tokens."""
    text = str(text).lower()
    text = URL_RE.sub(" urltoken ", text)
    text = text.replace("$", " dollartoken ")
    text = NUM_RE.sub(" numtoken ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_pipeline(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, stop_words="english",
                                  ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", clf),
    ])


def load_data(path):
    df = pd.read_csv(path)
    # Accept common column names
    rename = {"v1": "label", "v2": "text", "category": "label", "message": "text",
              "Category": "label", "Message": "text", "body": "text"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    if not {"label", "text"} <= set(df.columns):
        raise SystemExit("CSV needs 'label' and 'text' columns (label values: spam/ham or 1/0).")
    df = df.dropna(subset=["label", "text"]).drop_duplicates(subset="text")
    df["label"] = df["label"].astype(str).str.lower().map(
        {"spam": 1, "ham": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    return df


def plot_top_features(pipe, path, k=15):
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return
    names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_.ravel()
    order = np.argsort(coefs)
    ham_idx, spam_idx = order[:k], order[-k:]
    idx = np.concatenate([ham_idx, spam_idx])
    colors = ["#2a9d8f"] * k + ["#e76f51"] * k
    plt.figure(figsize=(8, 7))
    plt.barh(names[idx], coefs[idx], color=colors)
    plt.title("Top words: ham (left, teal) vs spam (right, orange)")
    plt.xlabel("Model coefficient")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="emails.csv")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_data(args.data)
    print(f"Loaded {len(df)} emails | spam share: {df['label'].mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=args.test_size, stratify=df["label"], random_state=args.seed)

    candidates = {
        "naive_bayes": MultinomialNB(alpha=0.1),
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "linear_svm": LinearSVC(class_weight="balanced"),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    results, fitted = {}, {}
    for name, clf in candidates.items():
        pipe = build_pipeline(clf)
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            "cv_f1_mean": round(float(cv_f1.mean()), 4),
            "cv_f1_std": round(float(cv_f1.std()), 4),
            "test_accuracy": round(accuracy_score(y_test, pred), 4),
            "test_precision": round(precision_score(y_test, pred), 4),
            "test_recall": round(recall_score(y_test, pred), 4),
            "test_f1": round(f1_score(y_test, pred), 4),
        }
        fitted[name] = pipe
        print(f"{name:22s} CV F1 {cv_f1.mean():.4f} ± {cv_f1.std():.4f} | test F1 {results[name]['test_f1']:.4f}")

    # Select by cross-validated F1 (on training data only) to avoid test-set leakage
    best = max(results, key=lambda n: results[n]["cv_f1_mean"])
    best_pipe = fitted[best]
    print(f"\nBest model by CV F1: {best}\n")
    print(classification_report(y_test, best_pipe.predict(X_test), target_names=["ham", "spam"]))

    joblib.dump(best_pipe, "spam_model.joblib")
    with open("metrics.json", "w") as f:
        json.dump({"best_model": best, "results": results}, f, indent=2)

    ConfusionMatrixDisplay.from_estimator(best_pipe, X_test, y_test, display_labels=["ham", "spam"], cmap="Blues")
    plt.title(f"Confusion matrix ({best})")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=130)
    plt.close()
    plot_top_features(best_pipe, "top_features.png")
    print("Saved: spam_model.joblib, metrics.json, confusion_matrix.png, top_features.png")


if __name__ == "__main__":
    main()
