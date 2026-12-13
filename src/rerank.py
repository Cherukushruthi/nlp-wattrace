"""Retriever with an extra method 'rerank': hybrid top-30 re-scored by a cross-encoder."""
from sentence_transformers import CrossEncoder
from retrieval import Retriever

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankRetriever(Retriever):
    def __init__(self, *args, rerank_model=CE_MODEL, **kw):
        super().__init__(*args, **kw)
        self.ce = CrossEncoder(rerank_model)

    def search(self, query, method="hybrid", k=5, allowed_docs=None, pool=50, rerank_pool=30):
        if method not in ("rerank", "rerank_adaptive"):
            return super().search(query, method, k, allowed_docs, pool)
        cands = super().search(query, "hybrid" if method == "rerank" else "adaptive", rerank_pool, allowed_docs, pool)
        if not cands:
            return []
        scores = self.ce.predict([(query, c["text"]) for c in cands], batch_size=32)
        order = sorted(range(len(cands)), key=lambda i: -scores[i])[:k]
        return [dict(cands[i], score=float(scores[i])) for i in order]