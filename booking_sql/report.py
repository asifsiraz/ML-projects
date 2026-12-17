"""Rebuild a synthetic booking ledger and print two Markdown tables."""
from pathlib import Path
import sqlite3
from contextlib import closing

HERE = Path(__file__).resolve().parent


def build(db):
    db.execute("PRAGMA foreign_keys = ON")
    for name in ("data.sql", "analysis.sql"):
        db.executescript((HERE / name).read_text(encoding="utf-8"))
    validate(db)


def validate(db):
    if db.execute("SELECT 1 FROM ledger WHERE net_inr < 0").fetchone():
        raise ValueError("Refunds exceed fare")


def report(db):
    tables = []
    for query in ("SELECT * FROM monthly ORDER BY month",
                  "SELECT * FROM retention ORDER BY cohort, month"):
        cursor = db.execute(query)
        rows = [[col[0] for col in cursor.description], ["---"] * len(cursor.description)]
        rows.extend(cursor)
        tables.append("\n".join("| " + " | ".join(
            "—" if cell is None else str(cell) for cell in row) + " |" for row in rows))
    return "\n\n".join(tables)


if __name__ == "__main__":
    with closing(sqlite3.connect(":memory:")) as conn:
        build(conn)
        print(report(conn))
