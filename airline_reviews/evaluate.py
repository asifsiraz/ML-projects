"""Evaluate a text classifier on a labelled CSV without fitting on test reviews."""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def clean(rows):
    unique = {}
    for row in rows:
        review = " ".join((row.get("reviews") or "").lower().split())
        label = (row.get("sentiment") or "").strip().lower()
        if not review or not label:
            raise ValueError("Every row needs reviews and sentiment")
        if unique.setdefault(review, label) != label:
            raise ValueError("Conflicting labels for the same review")
    return unique


THEMES = {
    "crew": r"crew|staff|attendants?",
    "baggage": r"bags?|baggage|luggage|suitcases?",
    "delays": r"delays?|delayed|late|on time",
    "food": r"food|meals?|breakfast|lunch|dinner",
}


def themes(unique):
    counts = {name: Counter() for name in THEMES}
    for review, label in unique.items():
        for name, pattern in THEMES.items():
            if re.search(r"\b(?:" + pattern + r")\b", review):
                counts[name][label] += 1
    return counts


def evaluate(rows):
    unique = clean(rows)
    x, y = list(unique), list(unique.values())
    if len(set(y)) < 2:
        raise ValueError("Need at least two sentiment classes")
    if min(Counter(y).values()) < 5:
        raise ValueError("Five-fold evaluation needs at least five unique reviews per class")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Word SVM": make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC(random_state=42)),
        "Character SVM": make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)), LinearSVC(random_state=42)),
    }
    lines = ["Five-fold out-of-fold predictions"]
    predictions = {}
    for name, model in models.items():
        predictions[name] = cross_val_predict(model, x, y, cv=folds)
        score = f1_score(y, predictions[name], average="macro")
        lines.append(f"{name} macro F1: {score:.3f}")
    predicted = predictions["Character SVM"]
    truth = y
    classes = sorted(set(y))
    lines.extend(["", "Character SVM", classification_report(truth, predicted, zero_division=0),
             f"Confusion matrix (actual rows, predicted columns): {classes}",
             str(confusion_matrix(truth, predicted, labels=classes)),
             "", f"Theme mentions across {len(x)} unique reviews by input label"])
    for theme, counts in themes(unique).items():
        lines.append(theme + ": " + ", ".join(f"{k}={counts[k]}" for k in classes))
    lines.append("\nHeld-out errors (unique review index, actual -> predicted)")
    for i, (actual, guess) in enumerate(zip(truth, predicted), 1):
        if actual != guess:
            lines.append(f"{i}: {actual} -> {guess}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", nargs="?", default=Path(__file__).with_name("sample.csv"))
    args = parser.parse_args()
    try:
        with open(args.csv_path, encoding="utf-8-sig", newline="") as stream:
            print(evaluate(csv.DictReader(stream)))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
