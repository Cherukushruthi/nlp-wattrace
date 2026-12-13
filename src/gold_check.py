"""Print queries with their gold answer and the matching source sentences, so a person can verify them.
  python src/gold_check.py show        -> 10 random not-yet-verified answerable queries
  python src/gold_check.py mark ID...  -> mark these ids as verified by the student"""
import json, random, re, sys
from pathlib import Path

P = Path("data/eval/queries_draft.json")
data = json.load(open(P, encoding="utf-8"))
qs = data["queries"]
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")

if sys.argv[1] == "show":
    pool = [q for q in qs if q["answerable"] and not q.get("verified")]
    random.Random(3).shuffle(pool)
    for q in sorted(pool[:10], key=lambda x: x["id"]):
        print("=" * 100)
        print(f"{q['id']} [{q['type']}] {q['query']}")
        print("GOLD ANSWER:", q["gold_answer"])
        nums = set(re.findall(r"\d[\d,]*(?:\.\d+)?", q["gold_answer"]))
        for ev in q["gold_evidence"]:
            doc, page = ev.split(":")
            units = json.load(open(f"data/processed/text/{doc}.json", encoding="utf-8"))["units"]
            text = next((u["text"] for u in units if str(u["page"]) == page), "")
            hits = [s.replace("\n", " ") for s in SENT.split(text) if any(n in s for n in nums)][:3]
            print(f"  SOURCE {ev}:")
            for h in hits or ["(no sentence on this page contains the numbers of the gold answer)"]:
                print("     -", h[:320])
elif sys.argv[1] == "mark":
    n = 0
    for q in qs:
        if q["id"] in sys.argv[2:]:
            q["verified"] = True
            q["verified_by"] = "student: read gold answer against the source sentences, 2026-12-13"
            n += 1
    json.dump(data, open(P, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("marked", n)
