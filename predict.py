
import argparse

import joblib

# train.py defines clean_text, which the saved pipeline references by name.
from train import clean_text  # noqa: F401


def classify(model, text):
    pred = model.predict([text])[0]
    if hasattr(model, "predict_proba"):
        score = model.predict_proba([text])[0][1]
    else:  # LinearSVC: use signed distance to the margin
        score = float(model.decision_function([text])[0])
    return ("SPAM" if pred == 1 else "HAM"), score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="email text to classify")
    ap.add_argument("--file", help="read the email from a text file")
    ap.add_argument("--model", default="spam_model.joblib")
    args = ap.parse_args()

    model = joblib.load(args.model)
    kind = "probability of spam" if hasattr(model, "predict_proba") else "decision score (>0 = spam)"

    if args.file:
        with open(args.file, encoding="utf-8", errors="ignore") as f:
            args.text = f.read()
    if args.text:
        label, score = classify(model, args.text)
        print(f"{label}  ({kind}: {score:.3f})")
        return

    print("Interactive mode - paste an email on one line, empty line to quit.")
    while True:
        line = input("> ").strip()
        if not line:
            break
        label, score = classify(model, line)
        print(f"  {label}  ({kind}: {score:.3f})")


if __name__ == "__main__":
    main()
