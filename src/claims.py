import json, re, sqlite3, random, collections
from pathlib import Path
import spacy

DB = Path("data/processed/wattrace.db")
nlp = spacy.load("en_core_web_sm")

NUM = r"\d[\d,]*(?:\.\d+)?"
UNIT = (r"(?:(?i:terawatt[- ]?hours?)|(?i:gigawatt[- ]?hours?)|(?i:megawatt[- ]?hours?)|(?i:kilowatt[- ]?hours?)"
        r"|(?i:watt[- ]?hours?)|(?i:gigawatts?)|(?i:megawatts?)|TWh|GWh|MWh|kWh|Wh|GW|MW|Mt"
        r"|gCO\s?[2\u2082]\s?e|mL|(?i:millilit(?:re|er)s?)|(?i:per ?cent)|%)")
PAT = re.compile(
    rf"(?P<btw>(?i:between|about|around|approximately)\s+)?(?P<n1>{NUM})(?:\s*(?P<u1>{UNIT}))?"
    rf"(?:\s*(?:-|\u2013|to|(?(btw)and|(?!)))\s*(?P<n2>{NUM}))?\s*(?P<u>{UNIT})(?![A-Za-z])")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def canon(u):
    s = re.sub(r"[\s-]+", "", u.lower()).replace("\u2082", "2")
    if s.startswith("gco"): return "gCO2e"
    for key, val in [("terawatt", "TWh"), ("twh", "TWh"), ("gigawatthour", "GWh"), ("gwh", "GWh"),
                     ("gigawatt", "GW"), ("gw", "GW"), ("megawatthour", "MWh"), ("mwh", "MWh"),
                     ("megawatt", "MW"), ("mw", "MW"), ("kilowatt", "kWh"), ("kwh", "kWh"),
                     ("watthour", "Wh"), ("wh", "Wh"), ("milli", "mL"), ("ml", "mL"),
                     ("percent", "%"), ("%", "%"), ("mt", "Mt")]:
        if s.startswith(key): return val
    return u


CUES = {
    "median": r"\bmedian\b", "mean_avg": r"\b(?:mean|average)\b", "typical": r"\btypical\b",
    "total": r"\btotal\b", "peak": r"\bpeak\b",
    "base_case": r"\bbase case\b", "lift_off": r"\blift-?off\b", "high_efficiency": r"\bhigh efficiency\b",
    "headwinds": r"\bheadwinds\b", "scenario": r"\b(?:scenario|case)s?\b",
    "location_based": r"\blocation-based\b", "market_based": r"\bmarket-based\b",
    "non_comprehensive": r"\bnon-comprehensive\b", "comprehensive": r"(?<!non-)\bcomprehensive\b",
    "active_only": r"\bonly considers active\b|\bactive (?:TPU|GPU|AI accelerator)\b",
}
CUES = {k: re.compile(v, re.I) for k, v in CUES.items()}
APPROX_ADJ = re.compile(r"(?:\b(?:approximately|around|about|roughly|nearly|almost)|~)\s*$", re.I)
BOUND_ADJ = re.compile(r"\b(more than|over|at least|up to|less than|under|no more than)\s+(?:(?:about|around|approximately)\s+)?$", re.I)
CHG_ADJ = re.compile(r"(?:\b(?:by|adding|adds?|increase of|growth of|rise of|rising by|falls? by|drops? by|up by)|[(,;]\s*up)\s+(?:(?:around|about|approximately|roughly|more than|nearly)\s+)?$", re.I)
PROJ = re.compile(r"project|forecast|expect|scenario|could|\bwill\b|outlook|\b(?:by|to) (?:19|20)\d{2}", re.I)
GROW = re.compile(r"increas|grow|rise|rose|\bup\b|doubl|tripl|quadrupl|declin|fall|drop|reduc|\bcut\b|jump|climb|add(?:ing|s)?\b", re.I)
SHARE = re.compile(r"\bshare\b|account(?:s|ed|ing)? for|\bof (?:the )?(?:total|global|world|U\.S\.|electricity|demand|consumption)", re.I)
TOPIC = {
    "data_centre": re.compile(r"data ?cent(?:re|er)s?", re.I),
    "ai": re.compile(r"\bAI\b|artificial intelligence|gemini|chatgpt|\bLLMs?\b|\bGPT", re.I),
    "per_prompt": re.compile(r"\bprompts?\b|\bquer(?:y|ies)\b|\binference\b|\btoken", re.I),
}
PRODUCTS = ["Gemini Apps", "Gemini", "ChatGPT", "Mistral", "Llama", "GPT-3", "GPT-4", "Copilot", "Claude"]
NOT_ENT = {"AI", "TWh", "GWh", "MWh", "kWh", "Wh", "GW", "MW", "Mt", "TPU", "GPU", "CPU", "IT", "BEMS"}


def blocks_of(text, fmt):
    lines = [l.strip() for l in text.split("\n")]
    if fmt != "pdf":
        return [l for l in lines if l]
    out, cur = [], ""
    for l in lines:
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


def nearest_year(sent, a, b):
    best = None
    for m in YEAR.finditer(sent):
        if re.match(r"[a-z]?\s*[;)]", sent[m.end():]) and re.search(r",\s*$", sent[:m.start()]):
            continue                                   # citation year, e.g. (Smith et al., 2021)
        d = 0 if a <= m.start() < b else (m.start() - b if m.start() >= b else a - m.end())
        key = (d, 0 if m.start() >= b else 1)
        if d <= 60 and (best is None or key < best[0]):
            best = (key, int(m.group()))
    return best[1] if best else None


ENERGY_UNITS = {"TWh", "GWh", "MWh", "kWh", "Wh", "GW", "MW", "mL", "gCO2e", "Mt"}
REL_TIME = re.compile(r"\b(?:today|now|currently)\b", re.I)


def claims_in_sentence(sent_span):
    s = sent_span.text.strip()
    out = []
    for m in PAT.finditer(s):
        try:
            v1 = float(m.group("n1").replace(",", ""))
            v2 = float(m.group("n2").replace(",", "")) if m.group("n2") else None
        except ValueError:
            continue
        unit = canon(m.group("u"))
        items = [(v1, v2, unit, m.start("n1"), m.end())]
        if v2 is not None:
            if re.fullmatch(r"(?:19|20)\d{2}", m.group("n1")) and not m.group("u1"):
                items = [(v2, None, unit, m.start("n2"), m.end())]            # n1 was a year
            elif m.group("u1") and canon(m.group("u1")) != unit:
                items = [(v1, None, canon(m.group("u1")), m.start("n1"), m.end("u1")),
                         (v2, None, unit, m.start("n2"), m.end())]              # two separate claims
        for val, high, u, a, b in items:
            pre = s[max(0, a - 45):a]
            cues = [k for k, rx in CUES.items() if rx.search(s)]
            rel = bool(REL_TIME.search(s[b:b + 20]))
            if rel:
                cues.append("relative_time")
            bm = BOUND_ADJ.search(pre)
            chg = bool(CHG_ADJ.search(pre))
            if u == "%":
                kind = "change" if chg else ("share" if SHARE.search(s) else "other")
            else:
                kind = "change" if chg else "level"
            topics = [k for k, rx in TOPIC.items() if rx.search(s)]
            on = ("data_centre" in topics) or ("per_prompt" in topics) or ("ai" in topics and u in ENERGY_UNITS)
            ents = {e.text for e in sent_span.ents if e.label_ in ("GPE", "LOC", "ORG", "NORP")} - NOT_ENT
            ents = {re.sub(r"^(?:The|the)\s+", "", re.sub(r"[\u2019']s$", "", e)) for e in ents}
            ents = {e for e in ents if not re.search(re.escape(e) + r"\s+et al", s) and e not in ("al.", "Al.")}
            ents |= {p for p in PRODUCTS if re.search(rf"\b{re.escape(p)}\b", s)}
            ents = {e for e in ents if not any(e != o and e in o for o in ents)}
            out.append(dict(
                sentence=s[:600], value=val, value_high=high, unit=u,
                year=None if rel else nearest_year(s, a, b),
                approx=int(bool(APPROX_ADJ.search(pre))), bound=bm.group(1).lower() if bm else None,
                kind=kind, modality="projection" if PROJ.search(s) else "unspecified",
                cues=json.dumps(cues), entities=json.dumps(sorted(ents)),
                topics=json.dumps(topics), on_topic=int(on)))
    return out


def main():
    con = sqlite3.connect(DB)
    docs = con.execute("SELECT doc_id, format FROM docs WHERE near_dup_of IS NULL ORDER BY doc_id").fetchall()
    skipped = [r[0] for r in con.execute("SELECT doc_id FROM docs WHERE near_dup_of IS NOT NULL")]
    print("indexing canonical docs:", len(docs), "| skipped near-duplicates:", skipped)
    con.execute("DROP TABLE IF EXISTS claims")
    con.execute("""CREATE TABLE claims (claim_id INTEGER PRIMARY KEY, doc_id TEXT, page INTEGER, sentence TEXT,
        value REAL, value_high REAL, unit TEXT, year INTEGER, approx INTEGER, bound TEXT, kind TEXT, modality TEXT,
        cues TEXT, entities TEXT, topics TEXT, on_topic INTEGER)""")
    n = 0
    for doc_id, fmt in docs:
        units = json.load(open(f"data/processed/text/{doc_id}.json", encoding="utf-8"))["units"]
        for u in units:
            for block in blocks_of(u["text"], fmt):
                if not PAT.search(block):
                    continue
                for sent in nlp(block[:100000]).sents:
                    for c in claims_in_sentence(sent):
                        n += 1
                        con.execute("INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                    (n, doc_id, u["page"], c["sentence"], c["value"], c["value_high"], c["unit"],
                                     c["year"], c["approx"], c["bound"], c["kind"], c["modality"],
                                     c["cues"], c["entities"], c["topics"], c["on_topic"]))
    con.commit()
    q = lambda sql: con.execute(sql).fetchall()
    print("\nclaims total:", q("SELECT COUNT(*) FROM claims")[0][0],
          "| on-topic (data centre / AI / prompt):", q("SELECT COUNT(*) FROM claims WHERE on_topic=1")[0][0])
    print("on-topic by unit:", dict(q("SELECT unit, COUNT(*) FROM claims WHERE on_topic=1 GROUP BY unit ORDER BY 2 DESC")))
    print("on-topic by doc:", dict(q("SELECT doc_id, COUNT(*) FROM claims WHERE on_topic=1 GROUP BY doc_id ORDER BY doc_id")))
    print("on-topic with a year:", q("SELECT COUNT(*) FROM claims WHERE on_topic=1 AND year IS NOT NULL")[0][0],
          "| ranges:", q("SELECT COUNT(*) FROM claims WHERE on_topic=1 AND value_high IS NOT NULL")[0][0])

    facts = [
        ("58 TWh in 2014", "unit='TWh' AND value=58 AND year=2014"),
        ("176 TWh in 2023", "unit='TWh' AND value=176 AND year=2023"),
        ("325-580 TWh range, 2028", "unit='TWh' AND value=325 AND value_high=580"),
        ("485 TWh in 2025", "unit='TWh' AND value=485 AND year=2025"),
        ("950 TWh in 2030", "unit='TWh' AND value=950 AND year=2030"),
        ("945 TWh in 2030", "unit='TWh' AND value=945 AND year=2030"),
        ("0.24 Wh", "unit='Wh' AND value=0.24"),
        ("0.10 Wh (active only)", "unit='Wh' AND value=0.1"),
        ("0.34 Wh", "unit='Wh' AND value=0.34"),
        ("approx 0.3 Wh", "unit='Wh' AND value=0.3 AND approx=1"),
        ("45% in 2024", "unit='%' AND value=45 AND year=2024"),
        ("approx 70 TWh (D10)", "unit='TWh' AND value=70 AND approx=1"),
        ("176 TWh spelled out (D11)", "doc_id='D11' AND unit='TWh' AND value=176"),
    ]
    print("\nknown-fact smoke test (facts I read in the earlier output; NOT an evaluation):")
    for name, cond in facts:
        r = q(f"SELECT doc_id, page FROM claims WHERE {cond} LIMIT 3")
        print(f"  {'FOUND' if r else 'MISSING':8}{name:28}{r}")

    random.seed(1)
    rows = q("SELECT doc_id,page,value,value_high,unit,year,approx,bound,kind,cues,entities,sentence FROM claims WHERE on_topic=1")
    print("\nrandom sample of 15 on-topic claims for hand-checking:")
    for r in random.sample(rows, min(15, len(rows))):
        d, p, v, vh, u, y, ap, bd, k, cu, en, s = r
        val = f"{v:g}" + (f"-{vh:g}" if vh else "")
        print(f"[{d} p{p}] {val} {u} | year={y} approx={ap} bound={bd} kind={k} cues={cu} ents={en}")
        print("     ", s[:160])
    con.close()


if __name__ == "__main__":
    main()