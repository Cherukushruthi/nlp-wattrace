"""NLI for claim pairs: baselines + fine-tuning.
 baseline 1: number/unit heuristic (no learning)
 baseline 2: pretrained NLI model, zero-shot
 model     : same pretrained model, fine-tuned on data/nli/train.jsonl
Labels (model order): 0 contradiction, 1 entailment, 2 neutral.
Usage (single-threaded, avoids the Mac segfault):
  OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false python src/train_nli.py
"""
import json, random, re, sys, time
from pathlib import Path

LABELS = ["contradiction", "entailment", "neutral"]
BASE = "cross-encoder/nli-deberta-v3-xsmall"
UNIT = r"(TWh|GWh|MWh|kWh|Wh|GW|MW|Mt|mL|%)"
NUM = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*" + UNIT + r"(?![A-Za-z])")


def parse(text):
    items = [(float(v.replace(",", "")), u) for v, u in NUM.findall(text)]
    years = {int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", text)}
    return items, years


def heuristic(premise, hyp):
    """Compare (value, unit) pairs; same unit + same value = entailment, same unit + other value = contradiction."""
    (hi, hy), (pi, py) = parse(hyp), parse(premise)
    match = mismatch = False
    for v, u in hi:
        same_unit = [pv for pv, pu in pi if pu == u]
        if any(abs(pv - v) <= 0.01 * max(abs(v), 1e-9) for pv in same_unit):
            match = True
        elif same_unit:
            mismatch = True
    if match:
        return "contradiction" if hy and py and not (hy & py) else "entailment"
    return "contradiction" if mismatch else "neutral"


def metrics(gold, pred):
    from sklearn.metrics import accuracy_score, f1_score
    return dict(accuracy=round(accuracy_score(gold, pred), 3), macro_f1=round(f1_score(gold, pred, average="macro"), 3),
                n=len(gold))


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def predict(model, tok, rows, bs=32):
    import torch
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            b = rows[i:i + bs]
            enc = tok([r["premise"] for r in b], [r["hypothesis"] for r in b], truncation="only_first",
                      max_length=192, padding=True, return_tensors="pt")
            out += [LABELS[j] for j in model(**enc).logits.argmax(-1).tolist()]
    return out


def main(epochs=3, bs=16, lr=3e-5, seed=0):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(seed); random.seed(seed)
    train, val = read("data/nli/train.jsonl"), read("data/nli/val.jsonl")
    gold = [r["label"] for r in val]
    res = {"heuristic_val": metrics(gold, [heuristic(r["premise"], r["hypothesis"]) for r in val])}
    print("baseline 1 (heuristic), val:", res["heuristic_val"])
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE)
    assert [model.config.id2label[i].lower() for i in range(3)] == LABELS, model.config.id2label
    res["zero_shot_val"] = metrics(gold, predict(model, tok, val))
    print("baseline 2 (pretrained, zero-shot), val:", res["zero_shot_val"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train) + bs - 1) // bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    t0 = time.time()
    for ep in range(epochs):
        model.train(); random.shuffle(train); total = 0.0
        for i in range(0, len(train), bs):
            b = train[i:i + bs]
            enc = tok([r["premise"] for r in b], [r["hypothesis"] for r in b], truncation="only_first",
                      max_length=192, padding=True, return_tensors="pt")
            loss = model(**enc, labels=torch.tensor([LABELS.index(r["label"]) for r in b])).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(); total += loss.item() * len(b)
        m = metrics(gold, predict(model, tok, val))
        print(f"epoch {ep + 1}: train loss {total / len(train):.3f} | val {m} | {time.time() - t0:.0f}s", flush=True)
    res["finetuned_val"] = m
    Path("models").mkdir(exist_ok=True); Path("results").mkdir(exist_ok=True)
    model.save_pretrained("models/nli_ft"); tok.save_pretrained("models/nli_ft")
    json.dump(res, open("results/nli_synthetic_val.json", "w"), indent=1)
    print("saved models/nli_ft and results/nli_synthetic_val.json")


if __name__ == "__main__":
    main()