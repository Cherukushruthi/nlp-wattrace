"""Experiment 2: how many hybrid candidates the cross-encoder re-scores (rerank_pool), dev split, chunk config w200_o40.
Usage: OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false python src/exp_pool.py"""
import json, time
from exp_chunks import first_hit
from rerank import RerankRetriever


def main():
    Q = [q for q in json.load(open("data/eval/queries_draft.json"))["queries"] if q["split"] == "dev" and q["answerable"]]
    R = RerankRetriever("w200_o40"); R.sync()
    R.search(Q[0]["query"], "rerank", 10)                       # warm-up so the first setting is not charged for start-up
    out = {}
    for pool in (10, 30, 60):
        ranks, t0 = [], time.time()
        for q in Q:
            ranks.append(first_hit(R.search(q["query"], "rerank", 10, rerank_pool=pool), set(q["gold_evidence"])))
        n = len(Q)
        out[pool] = dict(s1=sum(r == 1 for r in ranks) / n, s5=sum(r is not None and r <= 5 for r in ranks) / n,
                         mrr=sum(1 / r for r in ranks if r) / n, ms=(time.time() - t0) / n * 1000)
        print("pool", pool, {k: round(v, 2) for k, v in out[pool].items()}, flush=True)
    json.dump(out, open("results/rerank_pool_dev.json", "w"), indent=1)


if __name__ == "__main__":
    main()