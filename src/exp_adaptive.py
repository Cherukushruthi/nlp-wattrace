"""Ablation: adaptive method selection vs fixed hybrid fusion. Usage: python src/exp_adaptive.py dev
(The test split was already used once, so any test numbers from this script are post-hoc, not held-out.)"""
import json, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path
from evaluate import page_key, QUERIES
from rerank import RerankRetriever
from retrieval import adaptive_plan

split = sys.argv[1] if len(sys.argv) > 1 else "dev"
if split != "dev":
    print("NOTE: post-hoc run, the test split is no longer held-out.")
qs = [q for q in json.load(open(QUERIES, encoding="utf-8"))["queries"] if q["answerable"] and q["split"] == split]
R = RerankRetriever()
R.sync()
R.search("warm up the model", "hybrid", 1)
modes = Counter(adaptive_plan(q["query"])[2] for q in qs)
print(f"{len(qs)} answerable '{split}' queries | weighting chosen by the rules: {dict(modes)}")
out = {}
for m in ("hybrid", "adaptive", "rerank", "rerank_adaptive"):
    s1 = s5 = 0
    rr, lat = [], []
    bytype = defaultdict(list)
    for q in qs:
        gold = set(q["gold_evidence"])
        t0 = time.perf_counter()
        res = R.search(q["query"], m, 10)
        lat.append((time.perf_counter() - t0) * 1000)
        rel = [page_key(r) in gold for r in res]
        first = next((i for i, x in enumerate(rel, 1) if x), None)
        s1 += any(rel[:1])
        s5 += any(rel[:5])
        rr.append(1 / first if first else 0.0)
        bytype[q["type"]].append(any(rel[:5]))
    n = len(qs)
    out[m] = dict(s1=round(s1 / n, 2), s5=round(s5 / n, 2), mrr=round(statistics.mean(rr), 2),
                  ms=round(statistics.mean(lat), 1), s5_by_type={t: f"{sum(v)}/{len(v)}" for t, v in sorted(bytype.items())})
print(f"\n{'method':16}{'S@1':>6}{'S@5':>6}{'MRR':>6}{'ms':>8}")
for m, r in out.items():
    print(f"{m:16}{r['s1']:>6.2f}{r['s5']:>6.2f}{r['mrr']:>6.2f}{r['ms']:>8.1f}")
print("\nS@5 by query type:")
for t in sorted({q["type"] for q in qs}):
    print(f"  {t:13}" + "".join(f"  {m}: {out[m]['s5_by_type'][t]:>4}" for m in out))
Path("results").mkdir(exist_ok=True)
json.dump(dict(split=split, n=len(qs), weighting=dict(modes), metrics=out), open(f"results/adaptive_{split}.json", "w"), indent=1)
