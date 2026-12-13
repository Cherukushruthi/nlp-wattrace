import csv, hashlib, json, sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB = Path("data/processed/wattrace.db")
CSV_COLS = ["doc_id", "title", "publisher", "source_type", "format", "url",
            "publication_date", "date_accessed", "licence_or_terms",
            "version_note", "used_for", "notes"]

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS docs (
  doc_id TEXT PRIMARY KEY,
  {", ".join(c + " TEXT" for c in CSV_COLS[1:])},
  sha256 TEXT, n_units INTEGER, n_chars INTEGER, unit_type TEXT,
  added_at TEXT, doc_class TEXT, near_dup_of TEXT
)"""


def measure(row):
    fmt, doc = row["format"], row["doc_id"]
    raw = Path("data/raw") / fmt / f"{doc}.{fmt}"
    proc = Path("data/processed/text") / f"{doc}.json"
    if not raw.exists() or not proc.exists():
        return None
    units = json.load(open(proc, encoding="utf-8"))["units"]
    return {"sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
            "n_units": len(units),
            "n_chars": sum(len(u["text"]) for u in units),
            "unit_type": "page" if fmt == "pdf" else "document"}


def add_or_update(con, row):
    m = measure(row)
    if m is None:
        print("SKIP (missing raw or processed file):", row["doc_id"])
        return None
    exists = con.execute("SELECT 1 FROM docs WHERE doc_id=?", (row["doc_id"],)).fetchone()
    vals = {**{c: row[c] for c in CSV_COLS}, **m}
    cols = list(vals)
    upd = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "doc_id")
    con.execute(
        f"INSERT INTO docs ({', '.join(cols)}, added_at) "
        f"VALUES ({', '.join('?' * len(cols))}, ?) "
        f"ON CONFLICT(doc_id) DO UPDATE SET {upd}",
        [vals[c] for c in cols] + [datetime.now(timezone.utc).isoformat(timespec="seconds")])
    return "updated" if exists else "inserted"


def main():
    con = sqlite3.connect(DB)
    con.execute(SCHEMA)
    counts = {"inserted": 0, "updated": 0}
    for row in csv.DictReader(open("data/urls.csv", newline="", encoding="utf-8")):
        r = add_or_update(con, row)
        if r:
            counts[r] += 1
    con.commit()
    print(counts)
    print("\nrows by format:")
    for r in con.execute("SELECT format, COUNT(*), SUM(n_units), SUM(n_chars) FROM docs GROUP BY format"):
        print("  ", r)
    print("\nD01 vs D18:")
    for r in con.execute("SELECT doc_id, substr(sha256,1,16), n_units, n_chars, version_note FROM docs WHERE doc_id IN ('D01','D18')"):
        print("  ", r)
    con.close()


if __name__ == "__main__":
    main()