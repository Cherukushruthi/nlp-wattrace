"""Verification loop: if the first pass is too weak to answer, retrieve more once, then answer or abstain.
Wider second pass: rerank pool 60 (instead of 30), 16 main chunks (instead of 8), 6 per sub-query (instead of 3)."""
import investigate as inv
from verify import abstain, TAU


class Wide:
    """Wraps a retriever so that the cross-encoder sees a bigger candidate pool."""
    def __init__(self, R, pool=60):
        self.R, self.pool = R, pool

    def search(self, query, method="hybrid", k=5, **kw):
        if method == "rerank":
            kw.setdefault("rerank_pool", self.pool)
        return self.R.search(query, method, k, **kw)

    def __getattr__(self, name):
        return getattr(self.R, name)


def investigate_with_retry(query, R, tau=TAU):
    first = inv.investigate(query, R)
    why = abstain(first, tau)
    if why is None:
        return dict(first, retries=0, first_why=None, first_top=first["top_rerank"])
    old = inv.K_MAIN, inv.K_SUB
    inv.K_MAIN, inv.K_SUB = 16, 6
    try:
        second = inv.investigate(query, Wide(R, 60))
    finally:
        inv.K_MAIN, inv.K_SUB = old
    return dict(second, retries=1, first_why=why, first_top=first["top_rerank"])
