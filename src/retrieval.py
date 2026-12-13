import hashlib, heapq, json, math, random, re, sqlite3, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

DB = Path("data/processed/wattrace.db")
MODELS = Path("models")
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------------------------------------------------------- text normalisation
STOP = set("a an and are as at be been by for from has have in is it its of on or s that the their this to was were which with".split())
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+")


def norm(t):
    if t[0].isdigit():
        return t.replace(",", "")
    t = t.replace("center", "centre")                    # US/UK spelling: "data center" vs "data centre"
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]                                       # crude plural stripping, applied to documents and queries alike
    return t


def tokenize(text):
    return [norm(t) for t in TOKEN.findall(text.lower()) if t not in STOP]


# ---------------------------------------------------------------- BM25, written from scratch
class BM25:
    """score(q, d) = sum over query terms t of  idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    idf (lucene variant) = ln(1 + (N - df + 0.5) / (df + 0.5)), never negative.
    idf_mode="okapi" gives the classic ln((N-df+0.5)/(df+0.5)) with a floor; it exists only to verify against rank_bm25."""

    def __init__(self, k1=1.5, b=0.75, idf_mode="lucene"):
        self.k1, self.b, self.idf_mode = k1, b, idf_mode
        self.postings = {}          # term -> {chunk_id: term frequency}
        self.terms = {}             # chunk_id -> Counter of its terms (needed to remove a chunk again)
        self.dl = {}                # chunk_id -> length in tokens
        self.total = 0
        self._idf = None

    def add(self, cid, tokens):
        if cid in self.dl:
            self.remove(cid)
        tf = Counter(tokens)
        self.terms[cid], self.dl[cid] = tf, len(tokens)
        self.total += len(tokens)
        for t, f in tf.items():
            self.postings.setdefault(t, {})[cid] = f
        self._idf = None

    def remove(self, cid):
        for t in self.terms.pop(cid):
            del self.postings[t][cid]
            if not self.postings[t]:
                del self.postings[t]
        self.total -= self.dl.pop(cid)
        self._idf = None

    def idf_table(self):
        if self._idf is None:
            N = len(self.dl)
            if self.idf_mode == "lucene":
                self._idf = {t: math.log(1 + (N - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
            else:
                raw = {t: math.log(N - len(p) + 0.5) - math.log(len(p) + 0.5) for t, p in self.postings.items()}
                avg = sum(raw.values()) / len(raw)
                self._idf = {t: (v if v >= 0 else 0.25 * avg) for t, v in raw.items()}
        return self._idf

    def scores(self, query_tokens, allowed=None):
        N = len(self.dl)
        if N == 0:
            return {}
        avgdl, idf, s = self.total / N, self.idf_table(), defaultdict(float)
        for t in query_tokens:
            for cid, f in self.postings.get(t, {}).items():
                if allowed is None or allowed(cid):
                    s[cid] += idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.dl[cid] / avgdl))
        return s

    def search(self, query_tokens, k=10, allowed=None):
        return heapq.nlargest(k, self.scores(query_tokens, allowed).items(), key=lambda x: x[1])


# ---------------------------------------------------------------- dense retrieval (embeddings + FAISS)
PREFIX = {"bge": ("Represent this sentence for searching relevant passages: ", ""), "e5": ("query: ", "passage: ")}


def chunk_hash_id(cfg, cid):
    return int.from_bytes(hashlib.sha1(f"{cfg}|{cid}".encode()).digest()[:8], "big") & 0x7FFFFFFFFFFFFFFF


class Dense:
    def __init__(self, cfg, model_name=DEFAULT_MODEL, encoder=None):
        self.cfg, self.model_name, self.encoder, self._model = cfg, model_name, encoder, None
        slug = re.sub(r"\W+", "_", model_name)
        self.faiss_path = MODELS / f"dense_{cfg}_{slug}.faiss"
        self.meta_path = MODELS / f"dense_{cfg}_{slug}.json"
        self.index, self.meta = None, {}            # meta: int id -> [chunk_id, text_hash]
        if self.faiss_path.exists() and self.meta_path.exists():
            import faiss
            self.index = faiss.read_index(str(self.faiss_path))
            self.meta = {int(k): v for k, v in json.load(open(self.meta_path)).items()}

    def encode(self, texts, query=False):
        if self.encoder is not None:
            v = self.encoder(texts)
        else:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            qp, pp = next((p for k, p in PREFIX.items() if k in self.model_name.lower()), ("", ""))
            v = self._model.encode([(qp if query else pp) + t for t in texts], batch_size=32,
                                   normalize_embeddings=True, show_progress_bar=len(texts) > 64)
        return np.ascontiguousarray(v, dtype="float32")

    def sync(self, chunks):
        """Make the index match {chunk_id: text}: embed only new or changed chunks, drop vanished ones."""
        import faiss
        want = {chunk_hash_id(self.cfg, c): (c, hashlib.sha1(t.encode()).hexdigest()) for c, t in chunks.items()}
        stale = [i for i in self.meta if i not in want]
        changed = [i for i, (c, h) in want.items() if i not in self.meta or self.meta[i][1] != h]
        drop = stale + [i for i in changed if i in self.meta]
        if drop and self.index is not None:
            self.index.remove_ids(np.array(drop, dtype="int64"))
        for i in drop:
            self.meta.pop(i, None)
        if changed:
            vecs = self.encode([chunks[want[i][0]] for i in changed])
            if self.index is None:
                self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(vecs.shape[1]))
            self.index.add_with_ids(vecs, np.array(changed, dtype="int64"))
            for i in changed:
                self.meta[i] = list(want[i])
        if self.index is not None:
            MODELS.mkdir(exist_ok=True)
            faiss.write_index(self.index, str(self.faiss_path))
            json.dump({str(k): v for k, v in self.meta.items()}, open(self.meta_path, "w"))
        return len(changed), len(stale)

    def search(self, query, k=10, allowed_docs=None):
        if self.index is None or self.index.ntotal == 0:
            return []
        q = self.encode([query], query=True)
        kk = min(self.index.ntotal, k if allowed_docs is None else k * 20)
        D, I = self.index.search(q, kk)
        out = []
        for s, i in zip(D[0], I[0]):
            if i == -1:
                continue
            cid = self.meta[int(i)][0]
            if allowed_docs is not None and cid.split(":")[0] not in allowed_docs:
                continue
            out.append((cid, float(s)))
            if len(out) == k:
                break
        return out


# ---------------------------------------------------------------- fusion and the retriever
def rrf(rankings, k=60, weights=None):
    """Reciprocal Rank Fusion: score(d) = sum over rankings of w / (k + rank(d)). No score normalisation needed.
    weights = None gives the plain version (all weights 1)."""
    weights = weights or [1.0] * len(rankings)
    sc = defaultdict(float)
    for w, r in zip(weights, rankings):
        for rank, cid in enumerate(r, start=1):
            sc[cid] += w / (k + rank)
    return sorted(sc.items(), key=lambda x: -x[1])


def adaptive_plan(query):
    """Choose fusion weights (bm25, dense) from query characteristics. Rules fixed before the dev run:
    exact terms (numbers, units, named entities, regions) or a relationship question -> lexical weight 2;
    a plain descriptive question with none of these -> dense weight 2; years in the query -> boost chunks containing them."""
    from router import route
    r = route(query)
    exact = bool(r["numbers"] or r["entities"] or r["regions"]) or r["intent"] == "relationship"
    return ((2.0, 1.0) if exact else (1.0, 2.0)), r["years"], ("lexical" if exact else "semantic")


class Retriever:
    def __init__(self, cfg="w200_o40", model_name=DEFAULT_MODEL, encoder=None):
        self.cfg, self.bm25, self.dense, self.chunks = cfg, BM25(), Dense(cfg, model_name, encoder), {}

    def sync(self):
        con = sqlite3.connect(DB)
        texts = {c: t for c, t in con.execute("SELECT chunk_id, text FROM chunks WHERE cfg=?", (self.cfg,))}
        con.close()
        t0 = time.time()
        for cid in [c for c in self.chunks if c not in texts]:
            self.bm25.remove(cid)
        n_bm = 0
        for cid, t in texts.items():
            if self.chunks.get(cid) != t:
                self.bm25.add(cid, tokenize(t))
                n_bm += 1
        self.chunks = texts
        t_bm = time.time() - t0
        t0 = time.time()
        n_new, n_stale = self.dense.sync(texts)
        return dict(chunks=len(texts), bm25_added=n_bm, dense_added=n_new, dense_removed=n_stale,
                    sec_bm25=round(t_bm, 2), sec_dense=round(time.time() - t0, 2))

    def add_document(self, doc_id, max_words=200, overlap=40):
        import chunking
        chunking.build(max_words, overlap, only_docs=[doc_id])
        return self.sync()

    def search(self, query, method="hybrid", k=5, allowed_docs=None, pool=50):
        qt = tokenize(query)
        ok = None if allowed_docs is None else (lambda c: c.split(":")[0] in allowed_docs)
        if method == "bm25":
            ranked = self.bm25.search(qt, k, ok)
        elif method == "dense":
            ranked = self.dense.search(query, k, allowed_docs)
        else:
            a, b = self.bm25.search(qt, pool, ok), self.dense.search(query, pool, allowed_docs)
            if method == "adaptive":
                w, years, _ = adaptive_plan(query)
                fused = rrf([[c for c, _ in a], [c for c, _ in b]], weights=list(w))
                if years:
                    fused = sorted(((c, s * (1.5 if any(str(y) in self.chunks[c] for y in years) else 1.0)) for c, s in fused),
                                   key=lambda x: -x[1])
                ranked = fused[:k]
            else:
                ranked = rrf([[c for c, _ in a], [c for c, _ in b]])[:k]
        return [dict(chunk_id=c, doc_id=c.split(":")[0], page=int(c.split(":")[1]), score=s, text=self.chunks[c])
                for c, s in ranked]


def verify_bm25(R, n_queries=15, seed=0):
    from rank_bm25 import BM25Okapi
    ids = list(R.chunks)
    toks = [tokenize(R.chunks[c]) for c in ids]
    ref = BM25Okapi(toks)                                   # library defaults: k1=1.5, b=0.75, epsilon=0.25
    mine = BM25(idf_mode="okapi")
    for c, t in zip(ids, toks):
        mine.add(c, t)
    rnd, max_diff, overlaps = random.Random(seed), 0.0, []
    for _ in range(n_queries):
        pool = tokenize(R.chunks[rnd.choice(ids)])
        q = rnd.sample(pool, min(6, len(pool)))
        r = ref.get_scores(q)
        m = mine.scores(q)
        max_diff = max(max_diff, max(abs(r[i] - m.get(ids[i], 0.0)) for i in range(len(ids))))
        top_r = set(np.argsort(-r)[:10])
        top_m = {ids.index(c) for c, _ in heapq.nlargest(10, m.items(), key=lambda x: x[1])}
        overlaps.append(len(top_r & top_m) / 10)
    print(f"own BM25 vs rank_bm25 on {n_queries} queries: max |score difference| = {max_diff:.2e}, "
          f"mean top-10 overlap = {sum(overlaps) / len(overlaps):.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    R = Retriever()
    print("sync:", R.sync())
    if cmd == "demo":
        q = " ".join(sys.argv[2:]) or "median energy per Gemini prompt"
        for method in ("bm25", "dense", "hybrid"):
            t0 = time.time()
            res = R.search(q, method, 5)
            print(f"\n== {method}  ({(time.time() - t0) * 1000:.0f} ms) ==")
            for r in res:
                print(f"  {r['doc_id']} p{r['page']}  score={r['score']:.3f}  {r['text'][:110]!r}")
    elif cmd == "verify":
        verify_bm25(R)