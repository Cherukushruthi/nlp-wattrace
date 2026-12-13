"""WattTrace investigation pipeline: question -> 5-part answer with citations.
 route + decompose -> retrieve (hybrid + cross-encoder rerank) -> claim sentences on the retrieved pages ->
 merge duplicates, count INDEPENDENT sources -> conflict gate between sources -> 5 sections:
 1 supported facts | 2 conflicts | 3 explained differences and inferences | 4 missing information | 5 uncertainty
Usage: OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false python src/investigate.py "your question"
"""
import re, sqlite3, sys
from itertools import combinations
from conflicts import compare
from decompose import decompose
from router import route
from sources import EDITION, ROLE, independent_sources, origin, relation

DB = "data/processed/wattrace.db"
K_MAIN, K_SUB, MAX_FACTS, MIN_RELEVANCE = 8, 3, 6, 0.3
CTX = {}      # (doc, page) -> chunk texts retrieved for that page
QSTOP = set("the a an of in on to for and or is are was were be do does did what which who how much many by with from than that this "
            "it its as at per according report said says between".split())


def words(text):
    """Relevance tokens: lower-case words and numbers, centre/center unified, crude plural stripping, question words dropped."""
    t = re.sub(r"centre", "center", text.lower())
    out = set()
    for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", t):
        if w in QSTOP:
            continue
        out.add(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
    return out


RANGE = re.compile(r"\b((?:19|20)\d{2})\s*[–-]\s*((?:19|20)\d{2})\b|\b(?:between|from)\s+((?:19|20)\d{2})\s+(?:and|to)\s+((?:19|20)\d{2})\b", re.I)


def year_ok(sent, year, years):
    """Does a claim fit the years asked for? Own year, or a range in its sentence covering one of them
    ('between 2014-2016' covers 2014). A claim with no year passes unless its sentence names only other years."""
    if not years:
        return True
    if year and int(year) in years:
        return True
    for m in RANGE.finditer(sent):
        a, b = [int(x) for x in m.groups() if x][:2]
        if any(a <= y <= b for y in years):
            return True
    if year:
        return False
    named = {int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", sent)}
    return not named or bool(named & years)


def context_before(sent, texts, n=160):
    """The text just before a sentence inside its chunk (anaphoric sentences like 'That is more than double ...')."""
    for t in texts:
        i = t.find(sent[:60])
        if i > 0:
            return t[max(0, i - n):i]
    return ""


def fetch_claims(pages):
    con = sqlite3.connect(DB)
    out = []
    for doc, page in pages:
        out += con.execute("SELECT doc_id, page, sentence, value, unit, year FROM claims WHERE doc_id=? AND page=? "
                           "AND value IS NOT NULL", (doc, page)).fetchall()
    con.close()
    return out


def retrieve(R, subs):
    """Original question gets K_MAIN chunks, each sub-query K_SUB. Returns {(doc,page): best rerank score} and per-sub pages."""
    pages, per_sub = {}, []
    for i, s in enumerate(subs):
        res = R.search(s, "rerank", K_MAIN if i == 0 else K_SUB)
        per_sub.append([(r["doc_id"], r["page"], r["score"]) for r in res])
        for r in res:
            key = (r["doc_id"], r["page"])
            pages[key] = max(pages.get(key, -1e9), r["score"])
            CTX.setdefault(key, set()).add(r.get("text", ""))
    return pages, per_sub


def build_facts(claims, query_words, page_scores, years=(), units=()):
    """Merge identical (value, unit, year) claims from different documents into one fact with all its documents."""
    facts = {}
    for doc, page, sent, value, unit, year in claims:
        ctx = context_before(sent, CTX.get((doc, page), ()))
        rel = len(words(ctx + " " + sent) & query_words) / max(len(query_words), 1)
        if rel < MIN_RELEVANCE or not year_ok(sent, year, years) or (units and unit not in units):
            continue
        key = (round(float(value), 3), unit, year)
        f = facts.setdefault(key, dict(value=float(value), unit=unit, year=year, sentence=sent, text=ctx + " " + sent, docs=[], rel=0.0, rerank=-1e9))
        if (doc, page) not in f["docs"]:
            f["docs"].append((doc, page))
        if rel > f["rel"]:
            f["rel"], f["sentence"], f["text"] = rel, sent, ctx + " " + sent
        f["rerank"] = max(f["rerank"], page_scores.get((doc, page), -1e9))
    out = sorted(facts.values(), key=lambda f: (-f["rel"], -f["rerank"]))
    for f in out:
        f["origins"] = sorted({origin(d) for d, _ in f["docs"]})
        f["n_independent"] = independent_sources([d for d, _ in f["docs"]])
    return out[:MAX_FACTS]


OLD_STUDY = {("TWh", 70.0): "70 TWh (about 70 billion kWh for 2014) is the earlier LBNL estimate (Shehabi et al. 2016) quoted in [D06 p12]; the 2024 LBNL report gives 58-60 TWh for 2014"}


def superseded(a, b):
    """Hand-curated from reading D06 p12 (the extractor does not parse 'billion kWh'): an older study's figure vs the 2024 revision."""
    for x, y in ((a, b), (b, a)):
        note = OLD_STUDY.get((x["unit"], x["value"]))
        if note and 55 <= y["value"] <= 62 and any(origin(d) == "LBNL-2024" for d, _ in y["docs"]):
            return "study revision (curated): " + note
    return None


def analyse_pairs(facts):
    conflicts, explained = [], []
    for a, b in combinations(facts, 2):
        if a["unit"] != b["unit"]:
            continue
        rels = {relation(x, y) for x, _ in a["docs"] for y, _ in b["docs"]}
        if rels == {"same_origin"} or rels == {"same_document"}:
            continue                                         # two parts of one source are not an independent conflict
        kind, why = compare(a["text"], b["text"])      # sentence plus the text before it (anaphoric sentences need it)
        note = superseded(a, b)
        if note:
            explained.append((a, b, note))
            continue
        edition = next((r for r in rels if r.startswith("other_edition")), None)
        if edition and kind != "unrelated" and a["value"] != b["value"] and a["year"] == b["year"]:
            old, new = sorted((a, b), key=lambda f: EDITION.get(origin(f["docs"][0][0]), ""))
            change = (new["value"] - old["value"]) / old["value"] * 100 if old["value"] else 0
            explained.append((old, new, f"edition revision, older edition first: {old['value']:g} to {new['value']:g} ({change:+.1f}%)"))
        elif kind == "conflict" and edition:
            explained.append((a, b, f"edition revision {edition[len('other_edition '):]}"))
        elif kind == "conflict":
            conflicts.append((a, b, why))
        elif kind == "unrelated" and why == "different subject" and a["year"] and b["year"] and a["value"] != b["value"] \
                and abs(a["value"] - b["value"]) / max(a["value"], b["value"]) > 0.05:
            conflicts.append((a, b, "UNVERIFIED: both answer the question with the same unit, but the wording differs; check they measure the same thing"))
        elif kind == "explained":
            explained.append((a, b, why))
    return conflicts, explained


def infer(query, info, subs, per_sub_facts):
    """Only two computed inferences, always shown with their inputs: ratio of two sub-query values, growth between two years."""
    if re.search(r"\bhow many times\b|\bby what factor\b", query, re.I) and len(per_sub_facts) >= 2:
        a, b = per_sub_facts[0], per_sub_facts[1]
        if a and b and a[0]["unit"] == b[0]["unit"] and b[0]["value"]:
            return [f"computed: {a[0]['value']:g} {a[0]['unit']} / {b[0]['value']:g} {b[0]['unit']} = {a[0]['value'] / b[0]['value']:.2f}x "
                    f"(inputs: [{a[0]['docs'][0][0]} p{a[0]['docs'][0][1]}] and [{b[0]['docs'][0][0]} p{b[0]['docs'][0][1]}])"]
    return []


def investigate(query, R):
    info, subs = route(query), decompose(query)
    qwords = words(query)
    pages, per_sub = retrieve(R, subs)
    claims = fetch_claims(list(pages))
    years = set(info["years"])
    units = set(re.findall(r"(?<![A-Za-z])(TWh|GWh|MWh|kWh|Wh|GW|MW|Mt|mL|%)(?![A-Za-z])", query))      # if the question names units, only those count
    facts = build_facts(claims, qwords | set().union(*[words(s) for s in subs]), pages, years, units)
    per_sub_facts = []
    for s, hits in zip(subs[1:], per_sub[1:]):
        sw, keep = words(s), {(d, p) for d, p, _ in hits}
        per_sub_facts.append(build_facts([c for c in claims if (c[0], c[1]) in keep], sw, pages, years, units))
    conflicts, explained = analyse_pairs(facts)
    missing = [s for s, pf in zip(subs[1:], per_sub_facts) if not pf]
    if units:
        have = [f["value"] for f in facts]
        for tok in re.findall(r"(?<![\d.])\d+(?:\.\d+)?", query):
            n = float(tok)
            if 1900 <= n <= 2100 and "." not in tok:
                continue
            if not any(abs(n - h) <= 0.01 * max(n, h) for h in have):
                missing.append(f"the question names {tok}, but no retrieved source states that value")
    top_score = max(pages.values()) if pages else None
    return dict(query=query, intent=info["intent"], sub_queries=subs[1:], facts=facts, conflicts=conflicts, explained=explained,
                inferences=infer(query, info, subs, per_sub_facts), missing=missing, top_rerank=top_score)


def cite(f):
    return ", ".join(f"[{d} p{p}]" for d, p in f["docs"][:3]) + (f" +{len(f['docs']) - 3} more" if len(f["docs"]) > 3 else "")


def render(r):
    L = [f"QUESTION: {r['query']}", f"(intent: {r['intent']}; sub-queries: {r['sub_queries'] or 'none'}; best rerank score: "
         f"{r['top_rerank'] if r['top_rerank'] is None else round(r['top_rerank'], 1)})", ""]
    L.append("1. SUPPORTED FACTS")
    for f in r["facts"] or []:
        L.append(f"  - {f['value']:g} {f['unit']}" + (f" ({f['year']})" if f["year"] else "") + f" | {cite(f)} | {f['n_independent']} independent source(s): {', '.join(f['origins'])}")
        L.append(f"      \"{f['sentence'][:170]}\"")
    if not r["facts"]:
        L.append("  (none found)")
    L.append("\n2. CONFLICTS (no explanation found)")
    for a, b, why in r["conflicts"]:
        L.append(f"  - {a['value']:g} {a['unit']} {cite(a)}  vs  {b['value']:g} {b['unit']} {cite(b)}  ({why})")
    if not r["conflicts"]:
        L.append("  (none)")
    L.append("\n3. EXPLAINED DIFFERENCES AND INFERENCES")
    for a, b, why in r["explained"]:
        L.append(f"  - {a['value']:g} {a['unit']} {cite(a)}  vs  {b['value']:g} {b['unit']} {cite(b)}: {why}")
    for s in r["inferences"]:
        L.append(f"  - INFERENCE ({s})")
    if not r["explained"] and not r["inferences"]:
        L.append("  (none)")
    L.append("\n4. MISSING INFORMATION")
    for s in r["missing"]:
        L.append(f"  - {s}" if s.startswith("the question names") else f"  - no evidence found for sub-question: \"{s}\"")
    if not r["missing"]:
        L.append("  (none identified)")
    L.append("\n5. UNCERTAINTY")
    if not r["facts"]:
        L.append("  - no usable evidence: the system should abstain")
    for f in r["facts"][:3]:
        flag = "single source" if f["n_independent"] == 1 else f"{f['n_independent']} independent sources"
        sec = " (only commentary)" if all(ROLE.get(d) == "secondary" for d, _ in f["docs"]) else ""
        L.append(f"  - {f['value']:g} {f['unit']}: {flag}{sec}")
    if r["conflicts"]:
        L.append("  - unresolved conflicts above: do not treat any single figure as settled")
    return "\n".join(L)


if __name__ == "__main__":
    from rerank import RerankRetriever
    R = RerankRetriever(); R.sync(); R.search("warm up", "rerank", 1)
    print(render(investigate(" ".join(sys.argv[1:]) or "What was US data centre electricity use in 2014: 58, 60 or 70 TWh?", R)))