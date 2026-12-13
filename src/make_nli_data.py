"""Build synthetic NLI training/validation pairs from the claims table.
premise = a real claim sentence; hypothesis = a short statement built from the claim's fields.
 entailment    : hypothesis states the claim's own value (+year)
 contradiction : same statement with the value (or the year) changed
 neutral       : statement taken from another claim with a different unit
Docs are split train/val by hash so no sentence appears on both sides.
The natural (hand-labelled) test pairs are built separately and never used here.
"""
import hashlib, json, random, sqlite3
from collections import Counter
from pathlib import Path

DB = "data/processed/wattrace.db"
SKIP_DOCS = {"D01", "D14"}                 # near-duplicates of D18 / D15
FACTORS = [0.4, 0.5, 0.6, 1.5, 2.0, 3.0]


def fmt(v):
    v = float(v)
    return f"{v:.0f}" if v >= 100 else f"{v:.3g}"


def statement(v, unit, year):
    return f"{fmt(v)} {unit} is stated" + (f" for {year}" if year else "") + "."


def load():
    con = sqlite3.connect(DB)
    rows = con.execute("SELECT doc_id, sentence, value, value_high, unit, year, bound FROM claims "
                       "WHERE on_topic=1 AND value IS NOT NULL AND value_high IS NULL AND bound IS NULL "
                       "AND unit IS NOT NULL AND unit != ''").fetchall()
    con.close()
    seen, out = set(), []
    for doc, sent, v, vh, unit, year, bound in rows:
        n = len(sent.split())
        key = (sent, v, unit)
        if doc in SKIP_DOCS or key in seen or not (8 <= n <= 70):
            continue
        seen.add(key)
        out.append(dict(doc=doc, sent=sent, v=float(v), unit=unit, year=int(year) if year else None))
    return out


def build(seed=0):
    rnd = random.Random(seed)
    claims = load()
    by_unit = {}
    for c in claims:
        by_unit.setdefault(c["unit"], []).append(c)
    pairs = []
    for c in claims:
        split = "val" if int(hashlib.md5(c["doc"].encode()).hexdigest(), 16) % 5 == 0 else "train"
        base = dict(split=split, doc=c["doc"], premise=c["sent"])
        pairs.append(dict(base, hypothesis=statement(c["v"], c["unit"], c["year"]), label="entailment", kind="same"))
        if c["year"] and rnd.random() < 0.4:                      # year change
            y = c["year"] + rnd.choice([-3, -2, -1, 1, 2, 3])
            pairs.append(dict(base, hypothesis=statement(c["v"], c["unit"], y), label="contradiction", kind="year"))
        else:                                                    # value change (at least 20% apart)
            nv = c["v"] * rnd.choice(FACTORS)
            if fmt(nv) != fmt(c["v"]):
                pairs.append(dict(base, hypothesis=statement(nv, c["unit"], c["year"]), label="contradiction", kind="value"))
        others = [o for u, lst in by_unit.items() if u != c["unit"] for o in lst if o["doc"] != c["doc"]]
        if others:
            o = rnd.choice(others)
            pairs.append(dict(base, hypothesis=statement(o["v"], o["unit"], o["year"]), label="neutral", kind="other_unit"))
    return pairs


if __name__ == "__main__":
    pairs = build()
    Path("data/nli").mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val"):
        rows = [p for p in pairs if p["split"] == sp]
        with open(f"data/nli/{sp}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(sp, len(rows), dict(Counter(r["label"] for r in rows)), "docs:", sorted({r["doc"] for r in rows}))
    for p in __import__("random").Random(1).sample(pairs, 6):
        print("\n", p["label"], "|", p["premise"][:150], "\n   =>", p["hypothesis"])