import json
from pathlib import Path
KEYS = ["945", "176", "0.24", "0.34", "TWh"]
EXPECT = {
 "D01": [5, 4, 0, 0, 94], "D02": [1, 0, 0, 0, 7], "D03": [1, 0, 0, 0, 9],
 "D04": [0, 0, 0, 0, 4], "D05": [1, 0, 0, 0, 1], "D06": [0, 3, 0, 2, 26],
 "D07": [0, 0, 0, 0, 0], "D08": [0, 1, 0, 0, 3], "D09": [0, 1, 0, 0, 3],
 "D10": [0, 1, 0, 0, 2], "D11": [0, 4, 0, 0, 4], "D12": [0, 1, 0, 0, 2],
 "D13": [0, 0, 2, 0, 0], "D14": [0, 1, 7, 1, 0], "D15": [0, 1, 7, 1, 0],
 "D16": [0, 0, 2, 0, 0], "D17": [0, 0, 3, 2, 0],
}
bad = 0
for doc, exp in EXPECT.items():
    units = json.load(open(Path("data/processed/text") / f"{doc}.json"))["units"]
    text = "\n".join(u["text"] for u in units)
    got = [text.count(k) for k in KEYS]
    if got != exp:
        bad += 1
        print("MISMATCH", doc, "expected", exp, "got", got)
print("checked", len(EXPECT), "documents; mismatches:", bad)
t = json.load(open("data/processed/text/D18.json"))["units"]
print("D18 key counts (no baseline):", [sum(u["text"].count(k) for u in t) for k in KEYS])
