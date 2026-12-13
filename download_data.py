import csv, hashlib, time
from pathlib import Path
import requests

HEADERS = {"User-Agent": "WattTrace-student-project (academic use)"}
DELAY = 3
LOG = Path("data/download_log.csv")


def fetch(url, retries=3):
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60, allow_redirects=True)
            if r.status_code == 200:
                return r.content, 200
            last = r.status_code
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(DELAY * (i + 2))
    return None, last


def main():
    with open("data/urls.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    log = []
    for row in rows:
        if not row["url"]:
            continue  # manual download, nothing to fetch
        out = Path("data/raw") / row["format"] / f"{row['doc_id']}.{row['format']}"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            log.append((row["doc_id"], "skipped_exists", "", out.stat().st_size))
            continue
        content, status = fetch(row["url"])
        if content is None:
            print("FAILED", row["doc_id"], status)
            log.append((row["doc_id"], "failed", status, 0))
        else:
            out.write_bytes(content)
            h = hashlib.sha256(content).hexdigest()[:16]
            print("OK    ", row["doc_id"], len(content), h)
            log.append((row["doc_id"], "ok", h, len(content)))
        time.sleep(DELAY)
    with open(LOG, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "status", "hash_or_error", "bytes"])
        w.writerows(log)


if __name__ == "__main__":
    main()
