"""Experiment: embedding model choice / size. Dev split. Usage: python src/exp_embed.py"""
import json, statistics, time
from pathlib import Path
from evaluate import page_key, QUERIES
from rerank import RerankRetriever
from retrieval import DEFAULT_MODEL

MODELS = [(DEFAULT_MODEL, "22M"), ("BAAI/bge-small-en-v1.5", "33M"), ("sentence-transformers/all-mpnet-base-v2", "109M")]
qs = [q for q in json.load(open(QUERIES, encoding="utf-8"))["queries"] if q["answerable"] and q["split"] == "dev"]
out = {}
for name, size in MODELS:
    print(f"\n--- {name} ({size} parameters) ---", flush=True)
    R = RerankRetriever(model_name=name)
    t0 = time.time()
    R.sync()
    print(f"index built/loaded in {time.time() - t0:.0f} s", flush=True)
    sample = [R.chunks[c] for c in sorted(R.chunks)[:200]]
    t0 = time.perf_counter()
    R.dense.encode(sample)
    enc = (time.perf_counter() - t0) / 2          # seconds per 100 chunks
    R.search("warm up", "dense", 1)
    res = {}
    for m in ("dense", "hybrid", "rerank"):
        s1 = s5 = 0
        rr, lat = [], []
        for q in qs:
            gold = set(q["gold_evidence"])
            t0 = time.perf_counter()
            hits = R.search(q["query"], m, 10)
            lat.append((time.perf_counter() - t0) * 1000)
            rel = [page_key(h) in gold for h in hits]
            first = next((i for i, x in enumerate(rel, 1) if x), None)
            s1 += any(rel[:1]); s5 += any(rel[:5]); rr.append(1 / first if first else 0.0)
        n = len(qs)
        res[m] = dict(s1=round(s1 / n, 2), s5=round(s5 / n, 2), mrr=round(statistics.mean(rr), 2), ms=round(statistics.mean(lat), 1))
    out[name] = dict(params=size, encode_s_per_100_chunks=round(enc, 1), results=res)
    print(f"encoding: {enc:.1f} s per 100 chunks", flush=True)
    for m, r in res.items():
        print(f"  {m:8} S@1 {r['s1']:.2f}  S@5 {r['s5']:.2f}  MRR {r['mrr']:.2f}  {r['ms']:.1f} ms/query", flush=True)
    del R
Path("results").mkdir(exist_ok=True)
json.dump(out, open("results/embedding_dev.json", "w"), indent=1)
print("\nsaved results/embedding_dev.json")
