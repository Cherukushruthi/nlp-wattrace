"""Retrieval evaluation: BM25 vs dense vs hybrid on the answerable queries of one split.
Usage:  python src/evaluate.py dev      (use 'test' ONCE, at the very end)
"""
import json, math, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path
from rerank import RerankRetriever as Retriever

QUERIES = Path("data/eval/queries_draft.json")
METHODS = ("bm25", "dense", "hybrid", "rerank")
KS = (1, 3, 5, 10)


def page_key(r):
    return f"{r['doc_id']}:{r['page']}"


def run(split="dev", encoder=None, methods=METHODS):
    qs = [q for q in json.load(open(QUERIES, encoding="utf-8"))["queries"]
          if q["answerable"] and (split == "all" or q["split"] == split)]
    R = Retriever(encoder=encoder)
    print("sync:", R.sync())
    pages = Counter(":".join(c.split(":")[:2]) for c in R.chunks)
    missing = sorted({g for q in qs for g in q["gold_evidence"] if pages.get(g, 0) == 0})
    print(f"{len(qs)} answerable '{split}' queries")
    print("gold pages with NO chunk in the index:", missing or "none")
    R.search("warm up the model", "hybrid", 1)          # load embedding model before timing
    out, per_query = {}, defaultdict(dict)
    for m in methods:
        succ, mrr, ndcg, lat = Counter(), [], [], []
        by_type = defaultdict(list)
        for q in qs:
            gold = set(q["gold_evidence"])
            t0 = time.perf_counter()
            res = R.search(q["query"], m, 10)
            lat.append((time.perf_counter() - t0) * 1000)
            rel = [page_key(r) in gold for r in res]
            first = next((i for i, x in enumerate(rel, 1) if x), None)
            for k in KS:
                succ[k] += any(rel[:k])
            mrr.append(1 / first if first else 0.0)
            dcg = sum(1 / math.log2(i + 1) for i, x in enumerate(rel, 1) if x)
            n_rel = sum(pages.get(g, 0) for g in gold)
            ideal = sum(1 / math.log2(i + 1) for i in range(1, min(n_rel, 10) + 1))
            ndcg.append(dcg / ideal if ideal else 0.0)
            by_type[q["type"]].append(any(rel[:5]))
            per_query[q["id"]][m] = dict(first_rank=first, top1=page_key(res[0]) if res else None)
        n = len(qs)
        out[m] = dict(**{f"success@{k}": round(succ[k] / n, 3) for k in KS},
                      mrr=round(statistics.mean(mrr), 3), ndcg10=round(statistics.mean(ndcg), 3),
                      ms_mean=round(statistics.mean(lat), 1), ms_median=round(statistics.median(lat), 1),
                      success5_by_type={t: f"{sum(v)}/{len(v)}" for t, v in sorted(by_type.items())})
    print(f"\n{'method':8}" + "".join(f"{'S@' + str(k):>7}" for k in KS) + f"{'MRR':>7}{'nDCG10':>8}{'ms mean':>9}{'ms med':>8}")
    for m, r in out.items():
        print(f"{m:8}" + "".join(f"{r['success@' + str(k)]:>7.2f}" for k in KS) +
              f"{r['mrr']:>7.2f}{r['ndcg10']:>8.2f}{r['ms_mean']:>9.1f}{r['ms_median']:>8.1f}")
    print("\nSuccess@5 by query type (hits/queries):")
    for t in sorted({q["type"] for q in qs}):
        print(f"  {t:13}" + "".join(f"  {m}: {out[m]['success5_by_type'][t]:>5}" for m in methods))
    print("\nqueries where NO method has a gold page in its top 10:")
    for q in qs:
        if all(per_query[q["id"]][m]["first_rank"] is None for m in methods):
            print(f"  {q['id']} [{q['type']}] {q['query'][:70]} | gold={q['gold_evidence']} | top1={per_query[q['id']]['hybrid']['top1']}")
    Path("results").mkdir(exist_ok=True)
    json.dump(dict(split=split, n_queries=len(qs), metrics=out, per_query=per_query),
              open(f"results/retrieval_{split}.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if split in ("test", "all"):
        print("NOTE: the test split must be used once, for final numbers only.")
    run(split)