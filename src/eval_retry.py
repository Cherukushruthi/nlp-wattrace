"""Effect of the retry step on abstention. Usage: python src/eval_retry.py dev   (test = post-hoc, no longer held-out)"""
import json, sys
from pathlib import Path
from evaluate import QUERIES
from rerank import RerankRetriever
from selfcheck import investigate_with_retry
from verify import abstain

split = sys.argv[1] if len(sys.argv) > 1 else "dev"
if split != "dev":
    print("NOTE: post-hoc run, the test split is no longer held-out.")
qs = [q for q in json.load(open(QUERIES, encoding="utf-8"))["queries"] if q["split"] == split]
R = RerankRetriever()
R.sync()
rows = []
for q in qs:
    r = investigate_with_retry(q["query"], R)
    rows.append(dict(id=q["id"], answerable=q["answerable"], abstain_before=r["first_why"] is not None,
                     abstain_after=abstain(r) is not None, retried=r["retries"],
                     top_before=None if r["first_top"] is None else round(r["first_top"], 2),
                     top_after=None if r["top_rerank"] is None else round(r["top_rerank"], 2)))
ans = [x for x in rows if x["answerable"]]
una = [x for x in rows if not x["answerable"]]
print(f"{len(ans)} answerable, {len(una)} unanswerable queries ({split})")
print(f"retried: {sum(x['retried'] for x in rows)} queries")
print(f"false abstentions on answerable: before {sum(x['abstain_before'] for x in ans)}/{len(ans)}  after {sum(x['abstain_after'] for x in ans)}/{len(ans)}")
print(f"unanswerable correctly abstained: before {sum(x['abstain_before'] for x in una)}/{len(una)}  after {sum(x['abstain_after'] for x in una)}/{len(una)}")
print("rescued (abstained before, answers now):", [x["id"] for x in rows if x["abstain_before"] and not x["abstain_after"]])
print("retried but still abstain:", [(x["id"], x["top_before"], x["top_after"]) for x in rows if x["retried"] and x["abstain_after"]])
Path("results").mkdir(exist_ok=True)
json.dump(rows, open(f"results/retry_{split}.json", "w"), indent=1)
