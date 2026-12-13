"""Rule-based query decomposition (no language model). Turns one question into a list of sub-queries.
The ORIGINAL query is always kept first, so decomposition can only add evidence, never remove it.
  enumeration  "...use in 2014: 58, 60 or 70 TWh?"        -> one sub-query per candidate value
  comparison   "X than Y" / "X consistent with Y" / ...   -> one sub-query per side (conflict: also 'and', 'with')
  time points  "from 2014 to 2023", "between 2014 and 2023" -> one sub-query per year
Usage: python src/decompose.py   (prints the decomposition of every dev query)
"""
import json, re, sys
from router import ENTITIES, route

FILLER = r"^(?:how (?:many times|much|fast|did|does|has|have)\b(?:\s+(?:larger|higher|more|bigger))?(?:\s+(?:is|are))?|by what factor (?:did|does)?|what (?:was|is|were|are|did)|which|who|do|does|did|can|could|is|are|was|were)\b\s*"
NOISE = r"\b(?:contradict each other|be compared directly|according to the [\w ]+|each other|consistent|directly)\b"
NUMTOK = r"\d[\d.,]*(?:\s*[-–]\s*\d[\d.,]*)?\s*(?:TWh|GWh|MWh|kWh|Wh|GW|MW|Mt|mL|%)?"
SPLIT_MULTIHOP = r"\s+(?:than|versus|vs\.?|consistent with|compared (?:with|to))\s+"
SPLIT_CONFLICT = r"\s+(?:versus|vs\.?|and|or|with|than)\s+"


def clean(part, context):
    p = re.sub(NOISE, " ", part, flags=re.I)
    for _ in range(2):
        p = re.sub(FILLER, "", p.strip(" ,;:"), flags=re.I)
    p = re.sub(r"\s+", " ", p).strip(" ,;:?")
    has_entity = any(re.search(r"\b" + re.escape(e) + r"\b", p) for e in ENTITIES)
    return (p + " " + " ".join(context)).strip() if (p and not has_entity) else p


def decompose(query):
    q = query.strip().rstrip("?").strip()
    info = route(query)
    context = info["entities"]
    subs = []
    m = re.match(r"^(.*?):\s*((?:" + NUMTOK + r"\s*,\s*)+" + NUMTOK + r"?\s*(?:or|and)\s*" + NUMTOK + r")$", q, re.I)
    if m:                                                    # enumeration of candidate values
        stem, vals = m.group(1), re.split(r"\s*,\s*|\s+(?:or|and)\s+", m.group(2))
        unit = re.search(r"(TWh|GWh|MWh|kWh|Wh|GW|MW|Mt|mL|%)", m.group(2))
        subs += [f"{clean(stem, context)} {v.strip()}" + ("" if re.search(r"[A-Za-z%]", v) or not unit else " " + unit.group(1)) for v in vals if v.strip()]
    elif info["intent"] in ("multihop", "conflict"):
        parts = re.split(SPLIT_CONFLICT if info["intent"] == "conflict" else SPLIT_MULTIHOP, q, flags=re.I)
        if len(parts) >= 2:
            subs += [clean(p, context) for p in parts]
    if len(info["years"]) >= 2 and info["intent"] in ("temporal", "multihop") and len(subs) < 2:
        stem = re.sub(r"\b(?:between|from|since|in|to|and)\b\s*(?=\d{4})|\b(?:19|20)\d{2}\b|\b(?:change|changed|grow|grown|growth|fall|fell)\b", " ", q, flags=re.I)
        stem = clean(stem, context)
        subs += [f"{stem} {y}" for y in info["years"]]
    out, seen = [q], {q.lower()}
    for s in subs:
        s = re.sub(r"\s+", " ", s).strip()
        if len(s.split()) >= 2 and s.lower() not in seen:
            out.append(s); seen.add(s.lower())
    return out


if __name__ == "__main__":
    qs = [x for x in json.load(open("data/eval/queries_draft.json", encoding="utf-8"))["queries"] if x["split"] == "dev"]
    for x in qs:
        d = decompose(x["query"])
        print(f"{x['id']} [{x['type']}] -> {len(d) - 1} sub-queries")
        for s in d[1:]:
            print("      ", s)