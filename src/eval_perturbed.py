"""Recall test for conflict detection on REALISTIC sentences: take the hand-labelled ENTAILMENT pairs and change one
shared number in B (x0.5, x1.5, x2). Same wording, same scope, same period, different number => a true contradiction.
Reports how many of these the gate / NLI models flag. Usage: python src/eval_perturbed.py
"""
import json, re
from pathlib import Path
from conflicts import NUM, SAME_TOL, compare, norm, parse
from train_nli import BASE, predict, read

FACTORS = [0.5, 1.5, 2.0]


def fmt(v):
    return f"{v:.0f}" if v >= 100 else f"{v:.3g}"


def perturb(premise, hyp, factor):
    """Replace the first number in B that also occurs (same unit) in A. Returns new hypothesis or None."""
    pa, _ = parse(premise)
    hn = norm(hyp)
    for m in NUM.finditer(hn):
        v = float(re.sub(r"[ ,]", "", m.group(1)) + (m.group(2) or ""))
        if any(u == m.group(3) and abs(x - v) <= SAME_TOL * max(abs(x), abs(v), 1e-9) for x, u, _ in pa):
            nv = v * factor
            return hn[:m.start()] + fmt(nv) + " " + m.group(3) + hn[m.end():] if m.group(3) != "%" else hn[:m.start()] + fmt(nv) + "%" + hn[m.end():]
    return None


def main():
    rows = [r for r in read("data/nli/natural.jsonl") if r["label"] == "entailment"]
    items = []
    for r in rows:
        for f in FACTORS:
            h = perturb(r["premise"], r["hypothesis"], f)
            if h:
                items.append(dict(premise=r["premise"], hypothesis=h, label="contradiction", factor=f, docs=r["docs"]))
    print(f"{len(rows)} entailment pairs -> {len(items)} perturbed contradictions")
    gate = [compare(i["premise"], i["hypothesis"]) for i in items]
    res = {"n": len(items), "gate_recall": round(sum(g[0] == "conflict" for g in gate) / len(items), 3)}
    print("gate recall:", res["gate_recall"], "| gate outcomes:", {k: sum(g[0] == k for g in gate) for k in ("conflict", "explained", "unrelated", "agree")})
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    for name, path in (("zero-shot", BASE), ("fine-tuned", "models/nli_ft")):
        tok, model = AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path)
        p = predict(model, tok, items, bs=8)
        res[f"{name}_recall"] = round(sum(x == "contradiction" for x in p) / len(items), 3)
        res[f"{name}_plus_gate_recall"] = round(sum(x == "contradiction" and g[0] == "conflict" for x, g in zip(p, gate)) / len(items), 3)
        print(f"{name:11} NLI recall: {res[name + '_recall']} | NLI+gate (both) recall: {res[name + '_plus_gate_recall']}")
    Path("results").mkdir(exist_ok=True)
    json.dump(res, open("results/conflict_recall_perturbed.json", "w"), indent=1)
    miss = [(i, g) for i, g in zip(items, gate) if g[0] != "conflict"]
    print("\nperturbed pairs the gate did NOT flag (for the failure analysis):")
    for i, g in miss[:6]:
        print(f"  gate={g[0]} ({g[1][:60]}) x{i['factor']}\n    A: {i['premise'][:110]}\n    B: {i['hypothesis'][:110]}")


if __name__ == "__main__":
    main()