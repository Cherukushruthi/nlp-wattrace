import json, re, glob, itertools, random, sqlite3
from pathlib import Path
from datasketch import MinHash, MinHashLSH

K = 5              # shingle length in words
NUM_PERM = 128     # MinHash signature length
LSH_T = 0.5        # LSH candidate threshold on estimated Jaccard
J_NEAR = 0.7       # Jaccard >= this  -> near_duplicate
C_EXCERPT = 0.75   # containment >= this -> excerpt_of
DB = Path("data/processed/wattrace.db")


def shingles(text, k=K):
    w = re.findall(r"[a-z0-9.]+", text.lower())
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def minhash(sh):
    m = MinHash(num_perm=NUM_PERM, seed=1)
    m.update_batch([s.encode("utf-8") for s in sh])
    return m


def metrics(a, b):
    inter = len(a & b)
    union = len(a | b)
    small = min(len(a), len(b))
    return (inter / union if union else 0.0), (inter / small if small else 0.0)


def relation(J, C, same_hash=False):
    if same_hash:
        return "exact_duplicate"
    if J >= J_NEAR:
        return "near_duplicate"
    if C >= C_EXCERPT:
        return "excerpt_of"
    return ""


def load_all():
    docs = {}
    for p in sorted(glob.glob("data/processed/text/*.json")):
        d = json.load(open(p, encoding="utf-8"))
        docs[d["doc_id"]] = " ".join(u["text"] for u in d["units"])
    return docs


def main():
    docs = load_all()
    S = {d: shingles(t) for d, t in docs.items()}
    M = {d: minhash(s) for d, s in S.items()}
    con = sqlite3.connect(DB)
    sha = dict(con.execute("SELECT doc_id, sha256 FROM docs"))

    lsh = MinHashLSH(threshold=LSH_T, num_perm=NUM_PERM)
    for d, m in M.items():
        lsh.insert(d, m)
    cand = {tuple(sorted((d, o))) for d in M for o in lsh.query(M[d]) if o != d}

    rows, err, true_hi = [], [], []
    for a, b in itertools.combinations(sorted(S), 2):
        J, C = metrics(S[a], S[b])
        err.append(abs(M[a].jaccard(M[b]) - J))
        if J >= LSH_T:
            true_hi.append((a, b))
        rel = relation(J, C, sha.get(a) == sha.get(b))
        if rel:
            rows.append((a, b, round(J, 3), round(C, 3), rel))

    print("pairs checked:", len(err), "| mean |minhash - exact jaccard|: %.4f" % (sum(err) / len(err)),
          "| max: %.4f" % max(err))
    found = sum(p in cand for p in true_hi)
    print(f"LSH recall on pairs with exact Jaccard >= {LSH_T}: {found}/{len(true_hi)}"
          f" | candidates returned: {len(cand)} of {len(err)} possible pairs")
    print("\nrelations found (a, b, jaccard, containment, relation):")
    for r in rows:
        print("  ", r)

    con.execute("DROP TABLE IF EXISTS relations")
    con.execute("CREATE TABLE relations (doc_a TEXT, doc_b TEXT, jaccard REAL, containment REAL, relation TEXT)")
    con.executemany("INSERT INTO relations VALUES (?,?,?,?,?)", rows)

    # keep one document of each duplicate pair: the one with more pages, else the later id
    n_units = dict(con.execute("SELECT doc_id, n_units FROM docs"))
    con.execute("UPDATE docs SET near_dup_of = NULL WHERE doc_id NOT LIKE 'U%'")
    for a, b, J, C, rel in rows:
        if rel in ("exact_duplicate", "near_duplicate"):
            keep, drop = sorted((a, b), key=lambda d: (n_units[d], d), reverse=True)[:2]
            con.execute("UPDATE docs SET near_dup_of = ? WHERE doc_id = ?", (keep, drop))
    print("near_dup_of set:", con.execute("SELECT doc_id, near_dup_of FROM docs WHERE near_dup_of IS NOT NULL").fetchall())
    con.commit()

    print("\nsynthetic test (variants made from real documents; true overlap known):")
    print("source variant   kept_sentences  jaccard  containment  relation")
    rnd = random.Random(0)
    for src in ["D13", "D11", "D06"]:
        if src not in docs:
            continue
        sents = re.split(r"(?<=[.!?])\s+", docs[src])
        n = len(sents)
        variants = {}
        for frac in (0.05, 0.20, 0.40):
            variants[f"drop{int(frac * 100):02d}"] = [s for s in sents if rnd.random() > frac]
        variants["slice20"] = sents[n // 3: n // 3 + max(1, n // 5)]
        variants["slice05"] = sents[n // 3: n // 3 + max(1, n // 20)]
        for name, keep in variants.items():
            J, C = metrics(S[src], shingles(" ".join(keep)))
            print(f"{src:6} {name:9} {len(keep) / n:14.2f}  {J:7.3f}  {C:11.3f}  {relation(J, C) or '-'}")
    con.close()


if __name__ == "__main__":
    main()