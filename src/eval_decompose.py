"""Ablation: single query vs decomposed query, SAME chunk budget (5 chunks per sub-query incl. the original).
Evidence recall = share of gold pages (and gold documents) that appear in the retrieved set. Dev split only (unless 'test').
Usage: OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false python src/eval_decompose.py dev
"""
import json, statistics, sys
from pathlib import Path
from decompose import decompose
from rerank import RerankRetriever

PER = 5


def pages(res):
    return {f"{r['doc_id']}:{r['page']}" for r in res}


def main(split="dev"):
    qs = [q for q in json.load(open("data/eval/queries_draft.json", encoding="utf-8"))["queries"]
          if q["answerable"] and q["split"] == split]
    R = RerankRetriever()
    R.sync()
    R.search("warm up", "rerank", 1)
    rows = []
    for q in qs:
        subs = decompose(q["query"])
        if len(subs) < 2:
            continue
        gold = set(q["gold_evidence"]); gdocs = {g.split(":")[0] for g in gold}
        budget = PER * len(subs)
        single = pages(R.search(q["query"], "rerank", min(budget, 30)))
        multi = set()
        for s in subs:
            multi |= pages(R.search(s, "rerank", PER))
        f = lambda got: (len(gold & got) / len(gold), len({p.split(":")[0] for p in got} & gdocs) / len(gdocs), int(bool(gold & got)))
        rows.append(dict(id=q["id"], type=q["type"], n_sub=len(subs) - 1, single=f(single), decomposed=f(multi),
                         found_by_decomp_only=sorted((gold & multi) - single)))
    print(f"{len(rows)} {split} queries that decompose (equal budget: {PER} chunks per sub-query)\n")
    print(f"{'id':5}{'type':11}{'subs':>5} | page recall single -> decomposed | doc recall single -> decomposed")
    for r in rows:
        print(f"{r['id']:5}{r['type']:11}{r['n_sub']:>5} | {r['single'][0]:.2f} -> {r['decomposed'][0]:.2f}"
              f"{'':16}| {r['single'][1]:.2f} -> {r['decomposed'][1]:.2f}   {r['found_by_decomp_only'] or ''}")
    m = lambda k, i: round(statistics.mean(r[k][i] for r in rows), 3)
    out = dict(n=len(rows), page_recall_single=m("single", 0), page_recall_decomposed=m("decomposed", 0),
               doc_recall_single=m("single", 1), doc_recall_decomposed=m("decomposed", 1),
               any_gold_single=m("single", 2), any_gold_decomposed=m("decomposed", 2))
    print("\nmean:", out)
    Path("results").mkdir(exist_ok=True)
    json.dump(dict(summary=out, per_query=rows), open(f"results/decompose_{split}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dev")