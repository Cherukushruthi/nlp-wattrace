"""WattTrace verifier: (1) abstain when evidence is weak, (2) check a claimed number against the retrieved facts.
Independent test: take the numeric claim in each dev gold answer, make two corrupted copies (value x1.5 and x0.5) and
see whether the checker rejects the corrupted ones and accepts the correct one. The corruptions are made by a fixed
rule, not by the checker, so the test does not depend on the checker's own logic.
Usage: OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false python src/verify.py"""
import json, re
from investigate import investigate, words
from rerank import RerankRetriever

TAU = 4.5          # chosen from the gap between dev unanswerables (max 4.26) and answerables (min 4.79)
UNIT = r"(?<![A-Za-z])(TWh|GWh|MWh|kWh|Wh|GW|MW|Mt|mL|%)(?![A-Za-z])"
NUM = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*" + UNIT)


def abstain(result, tau=TAU):
    if not result["facts"]:
        return "no usable evidence"
    if result["top_rerank"] is None or result["top_rerank"] < tau:
        return f"best evidence score {result['top_rerank']:.2f} is below {tau}"
    return None


def close(a, b):
    return abs(a - b) <= 0.01 * max(abs(a), abs(b))


def check(claim, facts):
    """-> 'supported' (same unit, value within 1%), 'contradicted' (same unit, other values only), 'unsupported'."""
    if any(f["unit"] == claim["unit"] and close(f["value"], claim["value"]) for f in facts):
        return "supported"
    return "contradicted" if any(f["unit"] == claim["unit"] for f in facts) else "unsupported"


def best_overlap(cwords, claim, facts):
    """Highest word overlap between the claim sentence and the sentence of a fact with the same unit and value."""
    best = None
    for f in facts:
        if f["unit"] == claim["unit"] and close(f["value"], claim["value"]):
            fw = words(f["sentence"])
            o = len(cwords & fw) / max(1, min(len(cwords), len(fw)))
            best = o if best is None else max(best, o)
    return best


def variants(q):
    m = NUM.search(q["gold_answer"])
    if not m:
        return []
    v, u = float(m.group(1).replace(",", "")), m.group(2)
    return [("correct", v, u), ("x1.5", round(v * 1.5, 3), u), ("x0.5", round(v * 0.5, 3), u)]


def main():
    R = RerankRetriever(); R.sync()
    Q = [q for q in json.load(open("data/eval/queries_draft.json"))["queries"] if q["split"] == "dev"]
    rows, abst = [], []
    for q in Q:
        r = investigate(q["query"], R)
        why = abstain(r)
        abst.append((q["id"], q["answerable"], why))
        if not q["answerable"]:
            continue
        vs = variants(q)
        if vs:
            _, v0, u0 = vs[0]
            other = [f for f in r["facts"] if f["unit"] == u0 and not close(f["value"], v0)]
            if other:
                vs.append(("distractor", other[0]["value"], u0))
        for kind, v, u in vs:
            st = check({"value": v, "unit": u}, r["facts"])
            ov = best_overlap(words(q["gold_answer"]), {"value": v, "unit": u}, r["facts"])
            rows.append(dict(id=q["id"], kind=kind, value=v, unit=u, status=st, overlap=ov,
                             unit_only=any(f["unit"] == u for f in r["facts"])))
    ok = [x for x in rows if x["kind"] == "correct"]
    bad = [x for x in rows if x["kind"] != "correct"]
    res = dict(
        n_correct=len(ok), n_corrupted=len(bad),
        checker_accepts_correct=sum(x["status"] == "supported" for x in ok) / len(ok),
        checker_rejects_corrupted=sum(x["status"] != "supported" for x in bad) / len(bad),
        unit_only_baseline_rejects_corrupted=sum(not x["unit_only"] for x in bad) / len(bad),
        accept_all_baseline_rejects_corrupted=0.0,
        abstained_unanswerable=sum(1 for _, a, w in abst if not a and w), n_unanswerable=sum(1 for _, a, w in abst if not a),
        abstained_answerable=sum(1 for _, a, w in abst if a and w), n_answerable=sum(1 for _, a, w in abst if a),
        tau=TAU)
    print(json.dumps(res, indent=1))
    for kind in ("correct", "distractor"):
        o = sorted(round(x["overlap"], 2) for x in rows if x["kind"] == kind and x["overlap"] is not None)
        print(kind, "claim/fact sentence overlap, sorted:", o)
    print("\ncorrect claims the checker did NOT accept:")
    for x in ok:
        if x["status"] != "supported":
            print(" ", x["id"], x["value"], x["unit"], x["status"])
    print("corrupted claims the checker accepted:")
    for x in bad:
        if x["status"] == "supported":
            print(" ", x["id"], x["kind"], x["value"], x["unit"])
    print("abstentions:", [(i, a, w) for i, a, w in abst if w])
    json.dump(dict(summary=res, rows=rows, abstentions=abst), open("results/verifier_dev.json", "w"), indent=1)


if __name__ == "__main__":
    main()