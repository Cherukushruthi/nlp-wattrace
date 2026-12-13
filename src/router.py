"""Rule-based query router. Reads a query, returns an intent + extracted constraints.
Intents: conflict | relationship | multihop | temporal | lookup.
('lookup' = exact + semantic: rules cannot tell them apart, so they are merged.)
Rules were designed on the DEV queries only. Usage: python src/router.py dev
"""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path

RULES = [  # order = priority: first match wins
    ("conflict", [r"contradict", r"compared? directly", r"\bcomparable\b", r"\bdisagree", r"\bconflict",
                  r"\d[\d.]*\s*(?:TWh|Wh|Mt|%)?,\s*\d[\d.]*\s*(?:TWh|Wh|Mt|%)?,?\s*(?:or|vs\.?|versus)\s*\d",
                  r"\bwhich (?:figure|number|estimate) is (?:right|correct)"]),
    ("relationship", [r"^\s*who\b", r"\bwhich (?:laborator|organi[sz]ation|company|institution|agency|author|study|report)",
                      r"\bdisclosed\b", r"\bproduced the\b", r"\bpublished (?:by|the)\b"]),
    ("multihop", [r"\bhow many times\b", r"\bby what factor\b", r"\bwhat ratio\b", r"\bratio of\b",
                  r"\bcompound annual\b", r"\bCAGR\b", r"\btimes (?:larger|more|higher|bigger)\b"]),
    ("temporal", [r"\bchang(?:e|ed)\b", r"\bgrow(?:n|th)?\b", r"\bsince \d{4}", r"\bbetween \d{4} and \d{4}",
                  r"\bfrom \d{4} to \d{4}", r"\bover (?:one|the (?:past|last)|a) (?:year|decade)", r"\bfall(?:en)?\b",
                  r"\bfell\b", r"\btrend\b", r"\bevolv"]),
]
ENTITIES = ["Google", "Gemini", "OpenAI", "ChatGPT", "Microsoft", "Meta", "Anthropic", "IEA", "LBNL", "DOE",
            "Lawrence Berkeley", "FEMP", "CRS", "NVIDIA", "Altman", "TPU", "GPU"]
REGIONS = ["United States", "US", "U.S.", "worldwide", "global", "world", "Europe", "China", "India"]


def route(query):
    q = query.strip()
    intent = "lookup"
    for name, pats in RULES:
        if any(re.search(p, q, re.I) for p in pats):
            intent = name
            break
    years = sorted({int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", q)})
    numbers = re.findall(r"\b\d[\d,.]*(?:\s*[-–]\s*\d[\d,.]*)?\s*(?:TWh|GWh|MWh|kWh|Wh|GW|MW|Mt|%)?", q)
    numbers = [n.strip() for n in numbers if not re.fullmatch(r"(?:19|20)\d{2}", n.strip())]
    ents = [e for e in ENTITIES if re.search(r"\b" + re.escape(e) + r"\b", q)]
    regs = [r for r in REGIONS if re.search(r"\b" + re.escape(r) + r"\b", q, re.I)]
    return dict(intent=intent, years=years, numbers=numbers, entities=ents, regions=regs,
                needs_decomposition=intent in ("multihop", "temporal", "conflict"),
                needs_conflict_check=intent == "conflict" or len(numbers) >= 2)


GOLD = {"exact": "lookup", "semantic": "lookup", "temporal": "temporal", "relationship": "relationship",
        "multihop": "multihop", "conflict": "conflict"}


def evaluate(split="dev", path="data/eval/queries_draft.json"):
    qs = [q for q in json.load(open(path, encoding="utf-8"))["queries"]
          if q["answerable"] and (split == "all" or q["split"] == split)]
    wrong, conf = [], defaultdict(Counter)
    for q in qs:
        pred, gold = route(q["query"])["intent"], GOLD[q["type"]]
        conf[gold][pred] += 1
        if pred != gold:
            wrong.append((q["id"], gold, pred, q["query"][:70]))
    n = len(qs)
    acc = sum(conf[g][g] for g in conf) / n
    base = Counter(GOLD[q["type"]] for q in qs).most_common(1)[0]
    print(f"router accuracy on {split}: {acc:.2f} ({sum(conf[g][g] for g in conf)}/{n})  | majority baseline ('{base[0]}'): {base[1] / n:.2f}")
    print("per gold intent (correct/total):", {g: f"{conf[g][g]}/{sum(conf[g].values())}" for g in sorted(conf)})
    for w in wrong:
        print("  WRONG", w)
    return acc


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if split in ("test", "all"):
        print("NOTE: the test split must be used once, for final numbers only.")
    evaluate(split)
    if len(sys.argv) > 2:
        print(json.dumps(route(" ".join(sys.argv[2:])), indent=1))