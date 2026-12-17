"""Replay an hourly support queue on a chronological holdout."""
import argparse
import csv
import hashlib
import io
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
URL = ("https://raw.githubusercontent.com/ruchitgandhi/Twitter-Airline-Sentiment-Analysis/"
       "5df62f6635eb24008e26dc31a006fea6d89101ba/Tweets.csv")
SHA256 = "ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e"
CUTOFF = "2015-02-23"


def load(path):
    if path:
        data = Path(path).read_bytes()
    else:
        with urlopen(URL, timeout=45) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected file checksum. Use the pinned Tweets.csv snapshot.")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))


def normalize(text):
    text = re.sub(r"https?://\S+|@\w+", " ", text.lower())
    return " ".join(text.split())


def prepare(rows):
    unique, conflicts = {}, set()
    for r in rows:
        key = r["tweet_id"]
        prev = unique.setdefault(key, r)
        if any(prev[k] != r[k] for k in ("airline_sentiment", "negativereason", "text")):
            conflicts.add(key)
    counts = Counter(raw=len(rows), repeated_ids=len(rows)-len(unique), conflicts=len(conflicts))
    seen, train, test = set(), [], []
    for r in sorted(unique.values(), key=lambda x: (x["tweet_created"], x["tweet_id"])):
        if r["tweet_id"] in conflicts:
            continue
        text = normalize(r["text"])
        if not text or text in seen:
            counts["empty_or_repeat"] += 1
            continue
        seen.add(text)
        split = train if r["tweet_created"][:10] < CUTOFF else test
        split.append((text, r["airline_sentiment"] == "negative", r))
    return train, test, counts


def fit(train, test):
    # Only normalized message text reaches the vectorizer.
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LinearSVC(random_state=42, max_iter=5000))
    model.fit([x for x, _, _ in train], [y for _, y, _ in train])
    return model.decision_function([x for x, _, _ in test])


def replay(db, test, scores):
    db.execute("""CREATE TABLE predictions(
        id TEXT PRIMARY KEY, hour TEXT, stamp TEXT, score REAL, negative INTEGER, reason TEXT
    )""")
    db.executemany("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)", (
        (r["tweet_id"], r["tweet_created"][:13], r["tweet_created"], float(score),
         int(label), r["negativereason"])
        for (_, label, r), score in zip(test, scores, strict=True)))
    db.executescript((HERE / "queue.sql").read_text())


def table(headers, rows):
    return ["| " + " | ".join(map(str, row)) + " |"
            for row in [headers, ["---"] * len(headers), *rows]]


def report(rows):
    train, test, counts = prepare(rows)
    scores = fit(train, test)
    labels = np.array([y for _, y, _ in test])
    with closing(sqlite3.connect(":memory:")) as db:
        replay(db, test, scores)
        results = db.execute("SELECT * FROM performance ORDER BY pct").fetchall()
        reasons = db.execute("SELECT * FROM coverage ORDER BY total DESC, reason").fetchall()
        hours = db.execute("SELECT COUNT(DISTINCT hour) FROM predictions").fetchone()[0]
    summary = []
    for pct, size, fifo_size, total, fifo, hits, extra in results:
        if size != fifo_size:
            raise RuntimeError("Queue budgets differ")
        summary.append([f"{pct}%", size, fifo, hits, extra, f"{hits/size:.1%}", f"{hits/total:.1%}"])
    lines = [
        "# Replay results · 23–24 February 2015", "",
        f"From {counts['raw']:,} rows, collapse {counts['repeated_ids']} repeated IDs, "
        f"exclude {counts['conflicts']} IDs with conflicting annotations and skip "
        f"{counts['empty_or_repeat']} empty or repeated normalized messages.", "",
        f"Train on {len(train):,} messages through 22 February. Score {len(test):,} later messages "
        f"across {hours} hourly batches, including {labels.sum():,} negatives.", "",
        f"Average precision across the full holdout is {average_precision_score(labels, scores):.3f}. "
        f"Negative prevalence is {labels.mean():.3f}.", "",
        "## Same review capacity for both queues", "",
        *table(["Hourly budget", "Reviewed", "FIFO negatives", "SVM negatives", "Gain",
                "SVM precision", "SVM recall"], summary), "",
        "## Coverage at 20% capacity", "",
        *table(["Annotated reason", "Negatives", "FIFO found", "SVM found", "SVM recall (%)"], reasons),
        "", "Source and definitions are in the [case study](README.md).", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Local copy of the pinned public dataset")
    parser.add_argument("--check", action="store_true", help="Compare against the published report")
    args = parser.parse_args()
    try:
        result = report(load(args.csv))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.check and result != (HERE / "results.md").read_text(encoding="utf-8"):
        parser.error("Replay differs from published results")
    print(result, end="")
