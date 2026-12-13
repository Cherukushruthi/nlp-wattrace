"""Comparability gate: decide whether two claim sentences AGREE, differ for an EXPLAINABLE reason, are UNRELATED,
or are a real CONFLICT candidate. A conflict is raised only if nothing explains the difference.
Rules written a priori from the assignment's difference types (period, scope, entity, terminology); thresholds are
documented constants, not tuned on the test pairs.  Usage: python src/conflicts.py [--with-nli]
"""
import json, re, sys
from collections import Counter

NORMALISE = [(r"terawatt[- ]?hours?", "TWh"), (r"gigawatt[- ]?hours?", "GWh"), (r"watt[- ]?hours?", "Wh"),
             (r"million tonnes?(?: of CO2)?", "Mt"), (r"milliliters?|millilitres?", "mL"), (r"\bpercent\b", "%")]
UNIT = r"(TWh|GWh|MWh|kWh|Wh|GW|MW|Mt|mL|%)"
NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:[ ,]\d{3})+|\d+)(\.\d+)?\s*" + UNIT + r"(?![A-Za-z])")
APPROX = re.compile(r"\b(approximately|about|around|roughly|nearly|almost|estimated|typical|some)\b", re.I)
ROUND_TOL, SAME_TOL, MIN_OVERLAP, ALIGN_OVERLAP = 0.05, 0.01, 0.12, 0.4
YEAR_ANCHOR = "GATE_V1" not in __import__("os").environ   # v2 by default; GATE_V1=1 runs the old v1 (ablation)
DIMENSIONS = {  # dimension -> {label: regex}; a conflict is explained if both sides name DIFFERENT labels
    "region": {"US": r"\bU\.?S\.?\b|United States", "China": r"\bChina\b", "Europe": r"\bEurope\b", "Japan/Korea": r"Japan|Korea",
               "global": r"\bglobal(?:ly)?\b|\bworld(?:wide)?\b|world’s|world's"},
    "measure": {"supply": r"\bgeneration\b|\bsupply\b|\bsupplied\b", "demand": r"\bconsum\w+|\bdemand\b|\busage\b|\buse\b|\bused\b"},
    "statistic": {"median": r"\bmedian\b", "mean": r"\baverage\b|\bmean\b|\btypical\b"},
    "scenario": {"base": r"Base Case", "liftoff": r"Lift-Off", "efficiency": r"High Efficiency", "headwinds": r"Headwinds"},
    "accounting": {"location": r"location[- ]based", "market": r"market[- ]based", "active": r"active (?:TPU|GPU|chip)",
                   "comprehensive": r"comprehensive"},
    "quantity": {"emissions": r"\bemissions?\b|CO2", "electricity": r"\belectricity\b|\benergy\b", "capacity": r"\bcapacity\b|\bpower draw\b"},
    "kind": {"rate": r"per year|a year|annual(?:ly)?|per cent per|growth rate|\bgrows?\b|\bgrew\b", "level": r"\baccount(?:ed|s)? for\b|\bamount to\b"},
}
STOP = set("that this with from have been were will which their they also than more most such these those into over under "
           "between about around while where when what total data centre centres center centers electricity consumption "
           "global would could should being other only each both many much".split())


def norm(t):
    for a, b in NORMALISE:
        t = re.sub(a, b, t, flags=re.I)
    return t


def parse(t):
    t = norm(t)
    items = []
    for whole, dec, u in NUM.findall(t):
        digits = re.sub(r"[ ,.]", "", whole + (dec or "")).strip("0")
        items.append((float(re.sub(r"[ ,]", "", whole) + (dec or "")), u, max(len(digits), 1)))
    return items, {int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", t)}


def anchored(t):
    """(value, unit, sig_digits, year) where year = nearest year within 45 chars after the number, else before it."""
    t = norm(t)
    out = []
    for m in NUM.finditer(t):
        digits = re.sub(r"[ ,.]", "", m.group(1) + (m.group(2) or "")).strip("0")
        val = float(re.sub(r"[ ,]", "", m.group(1)) + (m.group(2) or ""))
        after = re.search(r"\b((?:19|20)\d{2})\b", t[m.end():m.end() + 45])
        before = re.findall(r"\b((?:19|20)\d{2})\b", t[max(0, m.start() - 45):m.start()])
        year = int(after.group(1)) if after else (int(before[-1]) if before else None)
        out.append((val, m.group(3), max(len(digits), 1), year))
    years = {int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", t)}
    if len(years) == 1:    # one year in the whole sentence: every number without a nearer year belongs to it
        out = [(v, u, n, y if y is not None else next(iter(years))) for v, u, n, y in out]
    return out


def consistent_rounding(x, nx, y, ny):
    """True if the value with fewer significant digits is just the other one rounded (0.3 vs 0.34, 60 vs 58)."""
    lo, nlo, hi = (x, nx, y) if nx < ny else (y, ny, x)
    return nx != ny and abs(float(f"{hi:.{nlo - 1}e}") - lo) <= 1e-9 * max(abs(lo), 1e-9)


def tags(t):
    out = {}
    for dim, labs in DIMENSIONS.items():
        found = {l for l, rx in labs.items() if re.search(rx, t, re.I)}
        if found:
            out[dim] = found
    return out


def words(t):
    return {w for w in re.findall(r"[a-z]{4,}", norm(t).lower()) if w not in STOP}


COMPONENT = re.compile(r"\bservers?\b|\bcooling\b|\bstorage\b|\bnetwork(?:ing)?\b|\baccelerated\b", re.I)


UNIT_WORD = re.compile(r"\b(?:TWh|GWh|MWh|kWh|Wh|(?:tera|giga|mega|kilo)watt-hours?)\b")


def near_unit(t):
    """Only the text close to an energy unit: component words elsewhere in the context say nothing about the number."""
    return " ".join(t[max(0, m.start() - 70): m.end() + 30] for m in UNIT_WORD.finditer(t))


def component_diff(a, b):
    """One sentence is about a hardware part (servers, cooling, ...) and the other is not: part vs whole, not a conflict."""
    ca, cb = ({m.lower().rstrip("s") for m in COMPONENT.findall(near_unit(t))} for t in (a, b))
    return f"component vs total ({'/'.join(sorted(ca ^ cb))})" if (ca ^ cb) and not (ca & cb) else None


SCOPE_CUE = re.compile(r"\bnon-comprehensive\b|\bonly (?:considers?|includes?|counts?|measures?|covers?)\b|\bexclud(?:es?|ing)\b|\bactive (?:TPU|GPU|accelerator)", re.I)


def scope_diff(a, b):
    """Exactly one sentence states a narrower measurement scope near its number: a scope difference, not a conflict."""
    wa, wb = (" ".join(t[max(0, m.start() - 150): m.end() + 30] for m in UNIT_WORD.finditer(t)) for t in (a, b))
    ma, mb = SCOPE_CUE.search(wa), SCOPE_CUE.search(wb)
    if bool(ma) != bool(mb):
        return f"scope ('{(ma or mb).group(0)}' stated for only one figure)"
    return None


def compare(a, b):
    (pa, ya), (pb, yb) = parse(a), parse(b)
    pairs = [(x, y, u, nx, ny) for x, u, nx in pa for y, v, ny in pb if u == v]
    if not pairs:
        return "unrelated", "no shared unit"
    part = component_diff(a, b) if YEAR_ANCHOR else None
    if part:
        return "explained", part
    sc = scope_diff(a, b) if YEAR_ANCHOR else None
    if sc:
        return "explained", sc
    ta, tb = tags(a), tags(b)
    if YEAR_ANCHOR:       # v2: compare numbers that belong to the SAME year ("88 TWh in 2023" vs "176 TWh in 2023")
        wa0, wb0 = words(a), words(b)
        shared_topic = any(d in ta and d in tb and ta[d] & tb[d] for d in ("quantity", "measure", "statistic"))
        if len(wa0 & wb0) / max(len(wa0 | wb0), 1) >= MIN_OVERLAP or shared_topic:
            aa, ab = anchored(a), anchored(b)
            for y, u, ny, yr in ab:
                same = [(x, nx) for x, u2, nx, yr2 in aa if u2 == u and yr2 is not None and yr2 == yr]
                if yr is None or not same:
                    continue
                if not any(abs(x - y) <= SAME_TOL * max(abs(x), abs(y), 1e-9) or consistent_rounding(x, nx, y, ny) for x, nx in same):
                    dims = [d for d in DIMENSIONS if d in ta and d in tb and ta[d] != tb[d] and not (ta[d] & tb[d])]
                    near = min(abs(x - y) / max(abs(x), abs(y), 1e-9) for x, _ in same)
                    if dims:
                        return "explained", "; ".join(f"{d} ({'/'.join(sorted(ta[d]))} vs {'/'.join(sorted(tb[d]))})" for d in dims)
                    if near <= ROUND_TOL and (APPROX.search(a) or APPROX.search(b)):
                        return "explained", "rounding/approximation"
                    return "conflict", f"same unit and year ({yr}), different value"
    scope = []
    if ya and yb and not (ya & yb):
        scope.append(f"period ({sorted(ya)} vs {sorted(yb)})")
    for dim in DIMENSIONS:
        if dim in ta and dim in tb and ta[dim] != tb[dim] and not (ta[dim] & tb[dim]):
            scope.append(f"{dim} ({'/'.join(sorted(ta[dim]))} vs {'/'.join(sorted(tb[dim]))})")
    if YEAR_ANCHOR and not scope and len(words(a) & words(b)) / max(len(words(a) | words(b)), 1) >= ALIGN_OVERLAP:
        for u in {q[2] for q in pairs}:      # near-identical wording: an unmatched number on each side = one value changed
            la, lb = [x for x, uu, _ in pa if uu == u], [y for y, uu, _ in pb if uu == u]
            ua = [x for x in la if not any(abs(x - y) <= max(SAME_TOL, ROUND_TOL) * max(abs(x), abs(y), 1e-9) for y in lb)]
            ub = [y for y in lb if not any(abs(x - y) <= max(SAME_TOL, ROUND_TOL) * max(abs(x), abs(y), 1e-9) for x in la)]
            if ua and len(ua) == len(ub):
                return "conflict", f"near-identical wording, {u} values differ ({ua} vs {ub})"
    if any(abs(x - y) <= SAME_TOL * max(abs(x), abs(y), 1e-9) or consistent_rounding(x, nx, y, ny) for x, y, _, nx, ny in pairs):
        return ("explained", "same number, different " + "; ".join(scope)) if scope else ("agree", "same value (up to rounding)")
    wa, wb = words(a), words(b)
    if len(wa & wb) / max(len(wa | wb), 1) < MIN_OVERLAP:
        return "unrelated", "different subject"
    reasons = list(scope)
    rel = min(abs(x - y) / max(abs(x), abs(y), 1e-9) for x, y, _, _, _ in pairs)
    if rel <= ROUND_TOL and (APPROX.search(a) or APPROX.search(b)):
        reasons.append("rounding/approximation")
    return ("explained", "; ".join(reasons)) if reasons else ("conflict", "same unit, similar subject, no explanation")


TO_NLI = {"agree": "entailment", "explained": "neutral", "unrelated": "neutral", "conflict": "contradiction"}


def main(with_nli=False):
    from train_nli import BASE, metrics, predict, read
    rows = read("data/nli/natural.jsonl")
    pred = [compare(r["premise"], r["hypothesis"]) for r in rows]
    gold = [r["label"] for r in rows]
    print(f"{len(rows)} natural pairs | gate relations:", dict(Counter(p[0] for p in pred)))
    g = [TO_NLI[p[0]] for p in pred]
    print("GATE alone      :", metrics(gold, g), "| false-conflict rate", round(sum(x == "contradiction" for x in g) / len(rows), 3))
    for r, p in zip(rows, pred):
        if p[0] == "conflict":
            print("   gate conflict:", r["premise"][:90], "||", r["hypothesis"][:90])
    out = {"gate_alone": dict(relations=dict(Counter(p[0] for p in pred)), false_conflict_rate=round(sum(x == "contradiction" for x in g) / len(rows), 3), **metrics(gold, g))}
    syn = [r for r in read("data/nli/train.jsonl") + read("data/nli/val.jsonl") if r["kind"] == "value"]
    hit = sum(compare(r["premise"], r["hypothesis"])[0] == "conflict" for r in syn)
    print(f"synthetic value-change contradictions flagged as conflict: {hit}/{len(syn)}")
    out["synthetic_value_recall"] = round(hit / max(len(syn), 1), 3)
    if with_nli:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok, model = AutoTokenizer.from_pretrained(BASE), AutoModelForSequenceClassification.from_pretrained(BASE)
        nli = predict(model, tok, rows, bs=8)
        comb = ["contradiction" if n == "contradiction" and p[0] == "conflict" else ("entailment" if n == "entailment" else "neutral") for n, p in zip(nli, pred)]
        fc = lambda L: round(sum(x == "contradiction" for x in L) / len(rows), 3)
        print("NLI alone       : false-conflict rate", fc(nli), "| NLI + gate (both must say conflict): false-conflict rate", fc(comb))
        out["nli_alone_false_conflict"], out["nli_plus_gate_false_conflict"] = fc(nli), fc(comb)
    json.dump(out, open("results/conflict_gate.json", "w"), indent=1)


if __name__ == "__main__":
    main("--with-nli" in sys.argv)