"""Interactive labelling of NATURAL claim pairs (test set for the NLI task; never used for training).
Premise A and hypothesis B are real sentences from two different documents that share a unit.
Labels:  e = entailment      (B says the same thing as A about the same quantity/period/scope)
         c = contradiction   (A and B cannot both be true for the same quantity, period AND scope)
         n = neutral         (compatible, unrelated, or different scope/period/definition)
         s = skip (unclear)  |  q = save and quit.   Progress is saved after every answer; re-run to resume.
Usage: python src/label_pairs.py [target_number_of_labelled_pairs]
"""
import json, random, re, sqlite3, sys
from pathlib import Path

DB, OUT = "data/processed/wattrace.db", Path("data/nli/natural.jsonl")
SKIP_DOCS = {"D01", "D14"}


def candidates(seed=1, per_kind=60, mode="mixed"):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    con = sqlite3.connect(DB)
    rows = con.execute("SELECT doc_id, page, sentence, value, unit FROM claims WHERE on_topic=1 AND value IS NOT NULL "
                       "AND value_high IS NULL AND bound IS NULL AND unit IS NOT NULL AND unit != ''").fetchall()
    con.close()
    seen, cl = set(), []
    for d, p, s, v, u in rows:
        if d in SKIP_DOCS or s in seen or not (8 <= len(s.split()) <= 70):
            continue
        seen.add(s); cl.append(dict(doc=d, page=p, sent=s, v=float(v), unit=u))
    sim = cosine_similarity(TfidfVectorizer(stop_words="english").fit_transform([c["sent"] for c in cl]))
    same, diff, near = [], [], []
    for i in range(len(cl)):
        for j in range(i + 1, len(cl)):
            a, b = cl[i], cl[j]
            if a["doc"] == b["doc"] or a["unit"] != b["unit"] or not (0.2 <= sim[i, j] < 0.9):
                continue
            rel = abs(a["v"] - b["v"]) / max(abs(a["v"]), abs(b["v"]), 1e-9)
            if rel <= 0.01:
                same.append((i, j))
            elif rel <= 0.2:
                near.append((i, j))
            else:
                diff.append((i, j))
    rnd = random.Random(seed)
    rnd.shuffle(same); rnd.shuffle(diff); rnd.shuffle(near)
    picked = near[:40] if mode == "near" else same[:per_kind // 2] + diff[:per_kind]
    rnd.shuffle(picked)
    return [dict(premise=cl[i]["sent"], hypothesis=cl[j]["sent"], docs=[cl[i]["doc"], cl[j]["doc"]],
                 pages=[cl[i]["page"], cl[j]["page"]]) for i, j in picked], len(same), len(diff) if mode != "near" else len(near)


def main(target=45, mode="mixed"):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(l) for l in open(OUT, encoding="utf-8")] if OUT.exists() else []
    seen = {(d["premise"], d["hypothesis"]) for d in done}
    cands, n_same, n_diff = candidates(mode=mode)
    print(f"{len(cands)} candidates (pool: {n_same} same-value pairs, {n_diff} different-value pairs); already labelled: {len(done)}\n")
    names = {"e": "entailment", "c": "contradiction", "n": "neutral"}
    for c in cands:
        if len(done) >= target:
            break
        if (c["premise"], c["hypothesis"]) in seen:
            continue
        print("=" * 90)
        print(f"A [{c['docs'][0]} p{c['pages'][0]}]: {c['premise']}\n")
        print(f"B [{c['docs'][1]} p{c['pages'][1]}]: {c['hypothesis']}\n")
        while True:
            a = input(f"[{len(done)}/{target}] Given A, is B  e=entailed / c=contradicted / n=neutral / s=skip / q=quit : ").strip().lower()
            if a in ("e", "c", "n", "s", "q"):
                break
        if a == "q":
            break
        if a == "s":
            continue
        done.append(dict(c, label=names[a]))
        with open(OUT, "w", encoding="utf-8") as f:
            for d in done:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    from collections import Counter
    print("\nsaved", len(done), "labelled pairs:", dict(Counter(d["label"] for d in done)), "->", OUT)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 45, sys.argv[2] if len(sys.argv) > 2 else "mixed")