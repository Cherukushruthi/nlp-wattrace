"""End-to-end system evaluation on one split. Usage: python src/eval_system.py dev|test  (run `test` ONCE, after freezing the code).
Metrics: router accuracy, abstention (unanswerable / answerable), numeric recall of gold numbers (system vs BM25-top-3 baseline),
conflict-section rate by query type, verifier test with corrupted claims."""
import json, sys
from investigate import investigate
from rerank import RerankRetriever
from router import route
from verify import abstain, check, variants, NUM, close

INTENT = {"exact": "lookup", "semantic": "lookup"}


def nums(text):
    return [(float(a.replace(",", "")), u) for a, u in NUM.findall(text)]


def found(vals, pool):
    return [any(u == pu and close(v, pv) for pv, pu in pool) for v, u in vals]


def mean(x):
    x = list(x)
    return round(sum(x) / len(x), 3) if x else None


def main(split):
    Q = [q for q in json.load(open("data/eval/queries_draft.json", encoding="utf-8"))["queries"] if q["split"] == split]
    R = RerankRetriever(); R.sync()
    rows, ver = [], []
    for q in Q:
        r = investigate(q["query"], R)
        ab = abstain(r)
        row = dict(id=q["id"], type=q["type"], answerable=q["answerable"], abstained=bool(ab), top=r["top_rerank"],
                   intent=route(q["query"])["intent"], flagged=bool(r["conflicts"] or r["explained"]))
        if q["answerable"]:
            gv = nums(q["gold_answer"])
            sys_pool = [] if ab else [(f["value"], f["unit"]) for f in r["facts"]]
            base_pool = nums(" ".join(h["text"] for h in R.search(q["query"], "bm25", 3)))
            if gv:
                row["sys_found"], row["base_found"] = mean(found(gv, sys_pool)), mean(found(gv, base_pool))
            vs = variants(q)
            if vs:
                _, v0, u0 = vs[0]
                other = [f for f in r["facts"] if f["unit"] == u0 and not close(f["value"], v0)]
                if other:
                    vs.append(("distractor", other[0]["value"], u0))
                for kind, v, u in vs:
                    ver.append(dict(id=q["id"], kind=kind, ok=check({"value": v, "unit": u}, r["facts"]) == "supported"))
        rows.append(row)
        print(row["id"], row["type"], "ABSTAIN" if ab else "answer", flush=True)
    ans = [x for x in rows if x["answerable"]]
    un = [x for x in rows if not x["answerable"]]
    rt = [x for x in rows if x["type"] != "unanswerable"]
    num = [x for x in ans if "sys_found" in x]
    S = dict(split=split, n=len(rows), n_answerable=len(ans), n_unanswerable=len(un),
             router_accuracy=mean(INTENT.get(x["type"], x["type"]) == x["intent"] for x in rt),
             abstain_on_unanswerable=mean(x["abstained"] for x in un), false_abstain_on_answerable=mean(x["abstained"] for x in ans),
             n_numeric=len(num), system_numeric_recall=mean(x["sys_found"] for x in num), baseline_numeric_recall=mean(x["base_found"] for x in num),
             system_all_numbers_found=mean(x["sys_found"] == 1 for x in num), baseline_all_numbers_found=mean(x["base_found"] == 1 for x in num),
             conflict_or_explained_shown_by_type={t: mean(x["flagged"] for x in rows if x["type"] == t) for t in sorted({x["type"] for x in rows})},
             verifier_accepts_correct=mean(v["ok"] for v in ver if v["kind"] == "correct"),
             verifier_rejects_value_corrupted=mean(not v["ok"] for v in ver if v["kind"] in ("x1.5", "x0.5")),
             verifier_rejects_distractor=mean(not v["ok"] for v in ver if v["kind"] == "distractor"))
    print(json.dumps(S, indent=1))
    json.dump(dict(summary=S, rows=rows, verifier=ver), open(f"results/system_{split}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])