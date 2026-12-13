import re, json, collections
from pathlib import Path
import xml.etree.ElementTree as ET
import pymupdf
from bs4 import BeautifulSoup

RAW = Path("data/raw")
OUT = Path("data/processed/text")
UI_LINES = {"cite report", "copy to clipboard", "share this report", "share",
            "twitter", "facebook", "linkedin", "bluesky", "email", "print",
            "report options", "download"}


def norm(line):
    """Lowercase, digits -> '#', collapse spaces, so '| 2' and '| 9' match."""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line.strip().lower()))


def extract_pdf(path):
    pages = [pg.get_text() for pg in pymupdf.open(path)]
    n = len(pages)
    count = collections.Counter()
    for t in pages:
        lines = [l for l in t.splitlines() if l.strip()]
        for key in {norm(l) for l in lines[:3] + lines[-3:]}:
            count[key] += 1
    threshold = max(4, int(0.05 * n))          # repeated on >= 5% of pages
    bad = {k for k, v in count.items() if v >= threshold or k == "#"}
    removed, units = collections.Counter(), []
    for i, t in enumerate(pages, start=1):
        lines = t.splitlines()
        nonempty = [j for j, l in enumerate(lines) if l.strip()]
        edge = set(nonempty[:3] + nonempty[-3:])   # only header/footer zone
        kept = []
        for j, l in enumerate(lines):
            if j in edge and norm(l) in bad:
                removed[norm(l)] += 1
                continue
            kept.append(l.rstrip())
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        units.append({"page": i, "text": text})
    return units, sum(len(t) for t in pages), removed


def extract_html(path):
    soup = BeautifulSoup(open(path, encoding="utf-8", errors="ignore").read(), "lxml")
    before = len(soup.get_text(" ", strip=True))
    title = soup.title.get_text(strip=True) if soup.title else ""
    if soup.find("main"):
        root, name = soup.find("main"), "main"
    elif soup.find("article"):
        root, name = soup.find("article"), "article"
    else:
        root, name = soup.body or soup, "body"
    for t in root.find_all(["nav", "header", "footer", "aside", "script",
                            "style", "noscript", "form", "svg"]):
        t.decompose()
    for el in root.find_all(["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr"]):
        el.append(soup.new_string("\n"))           # keep block boundaries
    raw = root.get_text(" ")
    lines = [re.sub(r"\s+", " ", l).strip() for l in raw.splitlines()]
    keep, skip = [], False
    for l in [x for x in lines if x]:
        if skip:
            skip = False
            continue
        low = l.lower()
        if low in UI_LINES:
            continue
        if low in ("next", "previous"):
            skip = True
            continue
        keep.append(re.sub(r"\s+([,.;:])", r"\1", l))
    text = "\n".join(keep)
    return [{"page": 1, "text": text}], before, name, title


def extract_xml(path):
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = ET.parse(path).getroot().find("a:entry", ns)
    title = " ".join(e.find("a:title", ns).text.split())
    summary = " ".join(e.find("a:summary", ns).text.split())
    meta = {"title": title,
            "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)],
            "published": e.find("a:published", ns).text}
    return [{"page": 1, "text": title + "\n" + summary}], len(title) + len(summary), meta


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{'doc':5}{'fmt':5}{'units':>6}{'before':>10}{'after':>10}  note")
    for p in sorted(RAW.glob("*/*")):
        doc_id, fmt = p.stem, p.suffix[1:]
        meta, note = {}, ""
        if fmt == "pdf":
            units, before, removed = extract_pdf(p)
            note = "; ".join(f"{v}x '{k[:35]}'" for k, v in removed.most_common(3))
        elif fmt == "html":
            units, before, root_name, title = extract_html(p)
            meta = {"title": title}
            note = f"root=<{root_name}>"
        elif fmt == "xml":
            units, before, meta = extract_xml(p)
        else:
            continue
        after = sum(len(u["text"]) for u in units)
        print(f"{doc_id:5}{fmt:5}{len(units):>6}{before:>10}{after:>10}  {note}")
        json.dump({"doc_id": doc_id, "format": fmt, "meta": meta, "units": units},
                  open(OUT / f"{doc_id}.json", "w", encoding="utf-8"), ensure_ascii=False)

    d = json.load(open(OUT / "D02.json"))["units"][0]["text"]
    print("\n=== D02 cleaned, first 400 chars ===\n" + d[:400])
    print("\n=== D02 cleaned, last 400 chars ===\n" + d[-400:])
    d6 = json.load(open(OUT / "D06.json"))["units"][9]["text"]
    print("\n=== D06 page 10 cleaned, first 300 chars ===\n" + d6[:300])


if __name__ == "__main__":
    main()
