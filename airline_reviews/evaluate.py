"""Evaluate a text classifier on a labelled CSV without fitting on test reviews."""
import argparse
import csv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def evaluate(rows):
    unique = {}
    for row in rows:
        review = " ".join((row.get("reviews") or "").lower().split())
        label = (row.get("sentiment") or "").strip().lower()
        if not review or not label:
            raise ValueError("Every row needs reviews and sentiment")
        if unique.setdefault(review, label) != label:
            raise ValueError("Conflicting labels for the same review")
    x, y = list(unique), list(unique.values())
    if len(set(y)) < 2:
        raise ValueError("Need at least two sentiment classes")
    train, test, labels, truth = train_test_split(x, y, stratify=y, test_size=.2, random_state=42)
    if set(labels) != set(truth):
        raise ValueError("Collect more examples for minority classes")
    pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC(random_state=42))
    pipeline.fit(train, labels)
    return classification_report(truth, pipeline.predict(test), zero_division=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    args = parser.parse_args()
    with open(args.csv_path, encoding="utf-8-sig", newline="") as stream:
        print(evaluate(csv.DictReader(stream)))
