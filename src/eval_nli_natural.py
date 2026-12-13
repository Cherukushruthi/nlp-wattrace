"""Score the NLI baselines and the fine-tuned model on the hand-labelled NATURAL pairs (data/nli/natural.jsonl).
Gold labels here are only entailment / neutral (no genuine contradictions exist in the corpus), so the key number is the
FALSE-CONFLICT RATE: share of non-contradiction pairs that a method calls 'contradiction'.
Usage: OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false python src/eval_nli_natural.py
"""
import json, sys
from collections import Counter
from pathlib import Path
from train_nli import BASE, LABELS, heuristic, metrics, predict, read


def report(name, rows, pred, out):
    gold = [r["label"] for r in rows]
    m = metrics(gold, pred)
    false_conf = sum(p == "contradiction" for p in pred) / len(rows)
    nb = [i for i, r in enumerate(rows) if "borderline" not in r]
    m_nb = metrics([gold[i] for i in nb], [pred[i] for i in nb])
    conf = Counter(zip(gold, pred))
    print(f"{name:22} acc {m['accuracy']:.2f} | macroF1 {m['macro_f1']:.2f} | false-conflict rate {false_conf:.2f} | "
          f"acc w/o borderline {m_nb['accuracy']:.2f} (n={m_nb['n']})")
    print("   confusion (gold -> pred):", {f"{g[:3]}->{p[:3]}": c for (g, p), c in sorted(conf.items())})
    out[name] = dict(**m, false_conflict_rate=round(false_conf, 3), acc_without_borderline=m_nb["accuracy"],
                     confusion={f"{g}->{p}": c for (g, p), c in conf.items()})
    return [(r, p) for r, p in zip(rows, pred) if p == "contradiction"]


def main():
    rows = read("data/nli/natural.jsonl")
    print(f"{len(rows)} natural pairs:", dict(Counter(r["label"] for r in rows)), "| borderline:", sum("borderline" in r for r in rows), "\n")
    out, flagged = {}, {}
    flagged["heuristic"] = report("baseline 1: heuristic", rows, [heuristic(r["premise"], r["hypothesis"]) for r in rows], out)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    for name, path in (("baseline 2: zero-shot", BASE), ("fine-tuned (synthetic)", "models/nli_ft")):
        tok, model = AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path)
        flagged[name] = report(name, rows, predict(model, tok, rows, bs=8), out)
    Path("results").mkdir(exist_ok=True)
    json.dump(out, open("results/nli_natural.json", "w"), indent=1)
    print("\nfalse conflicts of the fine-tuned model (for the failure analysis):")
    for r, _ in flagged["fine-tuned (synthetic)"][:6]:
        print(f"  [{r['docs'][0]} vs {r['docs'][1]}] gold={r['label']}\n    A: {r['premise'][:130]}\n    B: {r['hypothesis'][:130]}")


if __name__ == "__main__":
    main()