"""Experiment 1: chunk size (100 / 200 / 400 words) x retrieval method on the dev split.
Gold evidence is page-level (DOC:PAGE), so results are comparable across chunk sizes.
Usage: OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false python src/exp_chunks.py"""
import json, time
from rerank import RerankRetriever

CFGS = ("w100_o20", "w200_o40", "w400_o80")
METHODS = ("bm25", "dense", "hybrid", "rerank")


def first_hit(hits, gold):
    for i, h in enumerate(hits, 1):
        if f"{h['doc_id']}:{h['page']}" in gold:
            return i
    return None


def main():
    Q = [q for q in json.load(open("data/eval/queries_draft.json"))["queries"] if q["split"] == "dev" and q["answerable"]]
    out = {}
    for cfg in CFGS:
        R = RerankRetriever(cfg); R.sync()
        for m in METHODS:
            ranks, t0 = [], time.time()
            for q in Q:
                ranks.append(first_hit(R.search(q["query"], m, 10), set(q["gold_evidence"])))
            n = len(Q)
            out[f"{cfg}/{m}"] = dict(s1=sum(r == 1 for r in ranks) / n, s5=sum(r is not None and r <= 5 for r in ranks) / n,
                                    s10=sum(r is not None for r in ranks) / n, mrr=sum(1 / r for r in ranks if r) / n,
                                    ms=(time.time() - t0) / n * 1000)
            print(cfg, m, {k: round(v, 2) for k, v in out[f"{cfg}/{m}"].items()}, flush=True)
    json.dump(out, open("results/chunk_size_dev.json", "w"), indent=1)


if __name__ == "__main__":
    main()