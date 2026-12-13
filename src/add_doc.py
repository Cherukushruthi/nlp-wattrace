"""Add an uploaded document (pdf / html / txt) to the running system without rebuilding anything else.
Steps: save raw file -> extract text -> duplicate check (SHA-256, MinHash) -> metadata row -> claims -> chunks + BM25/dense index.
CLI test: OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false python src/add_doc.py FILE "question"
          ... python src/add_doc.py --remove U01
"""
import hashlib, json, re, sqlite3
from datetime import datetime, timezone
from pathlib import Path

import dedup
from extract import extract_pdf, extract_html
import claims as cl                      # loads spaCy once
from metadata import DB, SCHEMA

RAW = Path("data/raw")
PROC = Path("data/processed/text")


def next_id(con):
    nums = [int(r[0][1:]) for r in con.execute("SELECT doc_id FROM docs WHERE doc_id LIKE 'U%'") if r[0][1:].isdigit()]
    return f"U{(max(nums) + 1) if nums else 1:02d}"


def add_uploaded(name, data, R):
    ext = Path(name).suffix.lower().lstrip(".")
    ext = "html" if ext == "htm" else ext
    if ext not in ("pdf", "html", "txt"):
        raise ValueError("Supported formats: pdf, html, txt")
    con = sqlite3.connect(DB)
    con.execute(SCHEMA)
    doc_id = next_id(con)
    (RAW / ext).mkdir(parents=True, exist_ok=True)
    raw = RAW / ext / f"{doc_id}.{ext}"
    raw.write_bytes(data)

    if ext == "pdf":
        units = extract_pdf(raw)[0]
    elif ext == "html":
        units = extract_html(raw)[0]
    else:
        paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", data.decode("utf-8", "ignore"))]
        units = [{"page": 1, "text": "\n".join(p for p in paras if p)}]
    n_chars = sum(len(u["text"]) for u in units)
    if n_chars < 50:
        raw.unlink()
        con.close()
        raise ValueError("No usable text found (scanned PDF or empty file).")
    PROC.mkdir(parents=True, exist_ok=True)
    json.dump({"doc_id": doc_id, "format": ext, "meta": {"title": name}, "units": units},
              open(PROC / f"{doc_id}.json", "w", encoding="utf-8"), ensure_ascii=False)

    # duplicate detection
    sha = hashlib.sha256(data).hexdigest()
    known = {s: d for s, d in con.execute("SELECT sha256, doc_id FROM docs WHERE sha256 IS NOT NULL")}
    dup_of, note = None, ""
    if sha in known:
        dup_of, note = known[sha], "exact duplicate of " + known[sha]
    else:
        sh = dedup.shingles(" ".join(u["text"] for u in units))
        for d, t in dedup.load_all().items():
            if d == doc_id:
                continue
            J, C = dedup.metrics(sh, dedup.shingles(t))
            rel = dedup.relation(J, C)
            if rel == "near_duplicate":
                dup_of, note = d, f"near duplicate of {d} (Jaccard {J:.2f})"
                break
            if rel == "excerpt_of":
                note = f"excerpt of {d} (containment {C:.2f})"

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con.execute("INSERT INTO docs (doc_id,title,publisher,source_type,format,url,publication_date,date_accessed,"
                "licence_or_terms,notes,sha256,n_units,n_chars,unit_type,added_at,doc_class,near_dup_of) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (doc_id, name, "uploaded by user", "uploaded", ext, "", "", now[:10], "user-provided", note,
                 sha, len(units), n_chars, "page" if ext == "pdf" else "document", now, "uploaded", dup_of))
    info = dict(doc_id=doc_id, format=ext, pages=len(units), characters=n_chars, duplicate=note or "none", indexed=dup_of is None)
    if dup_of is not None:
        con.commit()
        con.close()
        info.update(claims=0, chunks=0, note="not indexed because it is a duplicate")
        return info

    n = 0
    for u in units:
        for block in cl.blocks_of(u["text"], ext):
            if not cl.PAT.search(block):
                continue
            for sent in cl.nlp(block[:100000]).sents:
                for c in cl.claims_in_sentence(sent):
                    con.execute("INSERT INTO claims (doc_id,page,sentence,value,value_high,unit,year,approx,bound,kind,"
                                "modality,cues,entities,topics,on_topic) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (doc_id, u["page"], c["sentence"], c["value"], c["value_high"], c["unit"], c["year"],
                                 c["approx"], c["bound"], c["kind"], c["modality"], c["cues"], c["entities"],
                                 c["topics"], c["on_topic"]))
                    n += 1
    con.commit()
    con.close()
    sync = R.add_document(doc_id)            # chunk this document only, update BM25 + dense index
    info.update(claims=n, chunks_in_index=sync["chunks"], bm25_added=sync["bm25_added"], dense_added=sync["dense_added"],
                seconds=round(sync["sec_bm25"] + sync["sec_dense"], 1))
    return info


def remove_uploaded(doc_id, R=None):
    assert doc_id.startswith("U"), "only uploaded documents can be removed"
    con = sqlite3.connect(DB)
    for t in ("claims", "chunks"):
        con.execute(f"DELETE FROM {t} WHERE doc_id=?", (doc_id,))
    con.execute("DELETE FROM docs WHERE doc_id=?", (doc_id,))
    con.commit()
    con.close()
    for p in list(RAW.glob(f"*/{doc_id}.*")) + [PROC / f"{doc_id}.json"]:
        p.unlink(missing_ok=True)
    return R.sync() if R else None


if __name__ == "__main__":
    import sys
    from rerank import RerankRetriever
    R = RerankRetriever()
    print("loaded:", R.sync())
    if sys.argv[1] == "--remove":
        print("removed:", remove_uploaded(sys.argv[2], R))
    else:
        p = Path(sys.argv[1])
        print(add_uploaded(p.name, p.read_bytes(), R))
        q = sys.argv[2] if len(sys.argv) > 2 else "energy"
        for h in R.search(q, "rerank", 3):
            print(h["doc_id"], "p%d" % h["page"], round(h["score"], 2), h["text"][:100])
