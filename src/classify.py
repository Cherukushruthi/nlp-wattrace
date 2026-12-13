import json, sqlite3, random
from pathlib import Path
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

DB = Path("data/processed/wattrace.db")
WINDOW_WORDS, MAX_WINDOWS = 200, 25

LABEL = {  # urls.csv source_type -> coarse class
    "report": "report", "report page": "report", "fact sheet": "report",
    "press release": "press_news", "news item": "press_news",
    "paper": "paper", "api metadata": "paper",
    "blog post": "blog_commentary", "commentary": "blog_commentary",
    "slides": "slides_landing", "landing page": "slides_landing",
}


def windows(text):
    w = text.split()
    chunks = [" ".join(w[i:i + WINDOW_WORDS]) for i in range(0, max(len(w), 1), WINDOW_WORDS)]
    chunks = [c for c in chunks if len(c.split()) >= 20] or [" ".join(w)]
    if len(chunks) > MAX_WINDOWS:
        idx = np.linspace(0, len(chunks) - 1, MAX_WINDOWS).astype(int)
        chunks = [chunks[i] for i in idx]
    return chunks


def groups_from_relations(con, ids):
    parent = {d: d for d in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in con.execute("SELECT doc_a, doc_b FROM relations"):
        parent[find(a)] = find(b)
    return {d: find(d) for d in ids}


def make_model():
    return make_pipeline(
        TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english"),
        LogisticRegression(max_iter=2000, class_weight="balanced"))


def main():
    con = sqlite3.connect(DB)
    meta = {r[0]: r[1] for r in con.execute("SELECT doc_id, source_type FROM docs")}
    ids = sorted(meta)
    y_doc = {d: LABEL[meta[d]] for d in ids}
    grp = groups_from_relations(con, ids)
    text = {d: " ".join(u["text"] for u in json.load(open(f"data/processed/text/{d}.json", encoding="utf-8"))["units"]) for d in ids}
    X, y, g = [], [], []
    for d in ids:
        for w in windows(text[d]):
            X.append(w); y.append(y_doc[d]); g.append(grp[d])
    X, y, g = np.array(X, dtype=object), np.array(y), np.array(g)
    print("documents:", len(ids), "| windows:", len(X), "| groups:", len(set(g)))
    print("class counts (documents):", {c: sum(v == c for v in y_doc.values()) for c in sorted(set(y_doc.values()))})

    pred_lr, pred_base = {}, {}
    for held in sorted(set(g)):
        te, tr = g == held, g != held
        clf = make_model().fit(X[tr], y[tr])
        classes = clf.classes_
        majority = max(set(y[tr]), key=list(y[tr]).count)
        for d in [d for d in ids if grp[d] == held]:
            P = clf.predict_proba(np.array(windows(text[d]), dtype=object)).sum(axis=0)
            pred_lr[d] = classes[int(P.argmax())]
            pred_base[d] = majority

    truth = [y_doc[d] for d in ids]
    for name, pr in [("majority-class baseline", pred_base), ("TF-IDF + logistic regression", pred_lr)]:
        p = [pr[d] for d in ids]
        acc = np.mean([a == b for a, b in zip(truth, p)])
        print(f"{name:30} doc accuracy {acc:.2f} | macro-F1 {f1_score(truth, p, average='macro'):.2f}")
    print("\nwrongly classified by TF-IDF+LR (leave-one-group-out):")
    for d in ids:
        if pred_lr[d] != y_doc[d]:
            print(f"  {d}: true={y_doc[d]} predicted={pred_lr[d]}")

    final = make_model().fit(X, y)
    Path("models").mkdir(exist_ok=True)
    joblib.dump(final, "models/doc_classifier.joblib")
    if "doc_class" not in [r[1] for r in con.execute("PRAGMA table_info(docs)")]:
        con.execute("ALTER TABLE docs ADD COLUMN doc_class TEXT")
    for d in ids:
        con.execute("UPDATE docs SET doc_class=? WHERE doc_id=?", (y_doc[d], d))
    con.commit()
    print("\nsaved models/doc_classifier.joblib and doc_class labels in the database")


if __name__ == "__main__":
    main()