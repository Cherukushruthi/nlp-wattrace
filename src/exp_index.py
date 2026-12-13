"""Experiment: exact (flat) vs approximate (HNSW, IVF) FAISS index for dense retrieval. Dev split. Usage: python src/exp_index.py"""
import json, statistics, time
from pathlib import Path
import numpy as np, faiss
from evaluate import QUERIES
from retrieval import Retriever

qs = [q for q in json.load(open(QUERIES, encoding="utf-8"))["queries"] if q["answerable"] and q["split"] == "dev"]
R = Retriever()
R.sync()
ids = sorted(R.chunks)
X = R.dense.encode([R.chunks[c] for c in ids])
qv = R.dense.encode([q["query"] for q in qs], query=True)
d = X.shape[1]
print(f"{len(ids)} chunks, {len(qs)} dev queries, dimension {d}")


def timed_search(index, Q, reps=30):
    index.search(Q, 10)
    t0 = time.perf_counter()
    for _ in range(reps):
        D, I = index.search(Q, 10)
    return (time.perf_counter() - t0) / (reps * len(Q)) * 1000, I


def pkey(pos):
    return ":".join(ids[pos].split(":")[:2])


def experiment(X, nlist, quality):
    flat = faiss.IndexFlatIP(d)
    t0 = time.perf_counter(); flat.add(X); b_flat = time.perf_counter() - t0
    _, I_exact = flat.search(qv, 10)
    hn = faiss.IndexHNSWFlat(d, 16, faiss.METRIC_INNER_PRODUCT)
    hn.hnsw.efConstruction = 64
    t0 = time.perf_counter(); hn.add(X); b_hn = time.perf_counter() - t0
    q = faiss.IndexFlatIP(d)
    ivf = faiss.IndexIVFFlat(q, d, nlist, faiss.METRIC_INNER_PRODUCT)
    t0 = time.perf_counter(); ivf.train(X[: min(len(X), 20000)]); ivf.add(X); b_ivf = time.perf_counter() - t0
    configs = [("flat (exact)", flat, b_flat, None), ("hnsw M16 efSearch16", hn, b_hn, ("hnsw", 16)),
               ("hnsw M16 efSearch64", hn, b_hn, ("hnsw", 64)), (f"ivf nlist{nlist} nprobe1", ivf, b_ivf, ("ivf", 1)),
               (f"ivf nlist{nlist} nprobe4", ivf, b_ivf, ("ivf", 4)), (f"ivf nlist{nlist} nprobe16", ivf, b_ivf, ("ivf", 16))]
    rows = []
    for name, idx, build, par in configs:
        if par and par[0] == "hnsw":
            idx.hnsw.efSearch = par[1]
        if par and par[0] == "ivf":
            idx.nprobe = par[1]
        ms, I = timed_search(idx, qv)
        row = dict(index=name, build_s=round(build, 3), ms_per_query=round(ms, 3),
                   recall10_vs_exact=round(float(np.mean([len(set(I[i]) & set(I_exact[i])) / 10 for i in range(len(qv))])), 3),
                   mb=round(len(faiss.serialize_index(idx)) / 1e6, 2))
        if quality:
            s5, rr = 0, []
            for i, qq in enumerate(qs):
                gold = set(qq["gold_evidence"])
                rel = [pkey(int(p)) in gold for p in I[i] if p >= 0]
                first = next((r for r, x in enumerate(rel, 1) if x), None)
                s5 += any(rel[:5]); rr.append(1 / first if first else 0.0)
            row.update(s5=round(s5 / len(qs), 2), mrr=round(statistics.mean(rr), 2))
        rows.append(row)
    return rows


def show(rows, quality):
    h = f"{'index':24}{'build s':>9}{'ms/query':>10}{'recall@10':>11}{'MB':>8}" + (f"{'S@5':>6}{'MRR':>6}" if quality else "")
    print(h)
    for r in rows:
        print(f"{r['index']:24}{r['build_s']:>9.3f}{r['ms_per_query']:>10.3f}{r['recall10_vs_exact']:>11.3f}{r['mb']:>8.2f}" +
              (f"{r['s5']:>6.2f}{r['mrr']:>6.2f}" if quality else ""))


print("\n== REAL corpus (dense retrieval only) ==")
real = experiment(X, 32, True)
show(real, True)
rng = np.random.default_rng(0)
big = np.repeat(X, 30, axis=0) + 0.02 * rng.standard_normal((len(X) * 30, d)).astype("float32")
big /= np.linalg.norm(big, axis=1, keepdims=True)
big = np.ascontiguousarray(big, dtype="float32")
print(f"\n== SYNTHETIC corpus: {len(big)} vectors (30 noisy copies of the real ones; latency and recall only, no quality) ==")
syn = experiment(big, 256, False)
show(syn, False)
Path("results").mkdir(exist_ok=True)
json.dump(dict(real=real, synthetic=syn, n_real=len(ids), n_synthetic=len(big)), open("results/index_dev.json", "w"), indent=1)
