import json, re, sys, sqlite3
from pathlib import Path

DB = Path("data/processed/wattrace.db")
MIN_WORDS = 40          # a trailing chunk shorter than this is merged into the previous one
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\u2022])")


def blocks_of(text, fmt):
    lines = [l.strip() for l in text.split("\n")]
    if fmt != "pdf":                       # HTML/XML: each line is already a block
        return [l for l in lines if l]
    out, cur = [], ""
    for l in lines:                        # PDF: re-join lines that were wrapped mid-sentence
        if not l:
            if cur: out.append(cur); cur = ""
            continue
        if cur and not re.search(r"[.!?:]$", cur):
            cur += " " + l
        else:
            if cur: out.append(cur)
            cur = l
    if cur: out.append(cur)
    return out


def sentences_of(text, fmt):
    sents = []
    for b in blocks_of(text, fmt):
        sents += [s for s in SENT_SPLIT.split(b) if s.strip()]
    return sents


def chunk_unit(text, fmt, max_words, overlap):
    """Sentence-aware windows of at most max_words, repeating ~overlap words between neighbours."""
    sents = []
    for s in sentences_of(text, fmt):      # tables/figures can form one huge "sentence": hard-split those
        w = s.split()
        if len(w) > 1.5 * max_words:
            sents += [" ".join(w[i:i + max_words]) for i in range(0, len(w), max_words)]
        else:
            sents.append(s)
    chunks, cur, cur_w = [], [], 0
    for s in sents:
        w = len(s.split())
        if cur and cur_w + w > max_words:
            chunks.append(" ".join(cur))
            keep, kw = [], 0
            for t in reversed(cur):        # carry the last sentences as overlap
                tw = len(t.split())
                if kw + tw > overlap: break
                keep.insert(0, t); kw += tw
            cur, cur_w = keep, kw
        cur.append(s); cur_w += w
    if cur:
        chunks.append(" ".join(cur))
    if len(chunks) > 1 and len(chunks[-1].split()) < MIN_WORDS:
        last = chunks.pop()
        chunks[-1] += " " + last
    return chunks


def build(max_words=200, overlap=40, only_docs=None):
    cfg = f"w{max_words}_o{overlap}"
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS chunks (cfg TEXT, chunk_id TEXT, doc_id TEXT, page INTEGER,
                   idx INTEGER, text TEXT, n_words INTEGER, PRIMARY KEY (cfg, chunk_id))""")
    q = "SELECT doc_id, format FROM docs WHERE near_dup_of IS NULL ORDER BY doc_id"
    docs = [d for d in con.execute(q).fetchall() if only_docs is None or d[0] in only_docs]
    rows_per_doc = {}
    for doc_id, fmt in docs:
        con.execute("DELETE FROM chunks WHERE cfg=? AND doc_id=?", (cfg, doc_id))   # re-adding a doc replaces its chunks
        units = json.load(open(f"data/processed/text/{doc_id}.json", encoding="utf-8"))["units"]
        n = 0
        for u in units:
            for i, c in enumerate(chunk_unit(u["text"], fmt, max_words, overlap)):
                con.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?,?)",
                            (cfg, f"{doc_id}:{u['page']}:{i}", doc_id, u["page"], i, c, len(c.split())))
                n += 1
        rows_per_doc[doc_id] = n
    con.commit()
    return cfg, con, rows_per_doc


if __name__ == "__main__":
    mw = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    ov = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    cfg, con, per = build(mw, ov)
    tot = con.execute("SELECT COUNT(*), AVG(n_words), MIN(n_words), MAX(n_words) FROM chunks WHERE cfg=?", (cfg,)).fetchone()
    print(f"config {cfg}: {tot[0]} chunks | mean words {tot[1]:.0f} | min {tot[2]} | max {tot[3]}")
    print("chunks per doc:", per)
    print("chunks with fewer than 20 words:", con.execute("SELECT COUNT(*) FROM chunks WHERE cfg=? AND n_words<20", (cfg,)).fetchone()[0])
    print("chunks with more than %d words:" % (mw * 1.5), con.execute("SELECT COUNT(*) FROM chunks WHERE cfg=? AND n_words>?", (cfg, mw * 1.5)).fetchone()[0])
    print("\nsample chunks:")
    for r in con.execute("SELECT chunk_id, n_words, substr(text,1,140) FROM chunks WHERE cfg=? AND doc_id IN ('D08','D18','D13') ORDER BY RANDOM() LIMIT 4", (cfg,)):
        print(" ", r)