"""Which documents are independent? Copies, excerpts and summaries of one study count as ONE source.
Mapping derived from data/urls.csv (publisher, date, 'used for' / version notes).
  origin  : the study/report a document comes from
  role    : primary (the study itself) | derivative (excerpt, summary, press, copy, metadata) | secondary (commentary)
  edition : publication date of that origin (for edition-revision differences)
"""
ORIGIN = {
    "D01": "IEA-2025", "D02": "IEA-2025", "D03": "IEA-2025", "D05": "IEA-2025", "D18": "IEA-2025",
    "D04": "IEA-2026",
    "D06": "LBNL-2024", "D07": "LBNL-2024", "D08": "LBNL-2024", "D09": "LBNL-2024", "D11": "LBNL-2024", "D12": "LBNL-2024",
    "D10": "DOE-FEMP-2025",
    "D13": "Google-2025", "D14": "Google-2025", "D15": "Google-2025", "D16": "Google-2025",
    "D17": "Commentary-TDS",
}
ROLE = {
    "D01": "primary", "D18": "primary", "D06": "primary", "D15": "primary", "D14": "derivative", "D10": "primary",
    "D02": "derivative", "D03": "derivative", "D05": "derivative", "D04": "primary", "D07": "derivative",
    "D08": "derivative", "D09": "derivative", "D11": "derivative", "D12": "derivative", "D13": "derivative",
    "D16": "derivative", "D17": "secondary",
}
EDITION = {"IEA-2025": "2025-04", "IEA-2026": "2026", "LBNL-2024": "2024-12", "DOE-FEMP-2025": "2025-07",
           "Google-2025": "2025-08", "Commentary-TDS": "2025"}
SERIES = {"IEA-2025": "IEA Energy and AI", "IEA-2026": "IEA Energy and AI"}      # same series, different edition


def origin(doc):
    return ORIGIN.get(doc, doc)


def independent_sources(docs):
    """Number of distinct origins among the given documents (commentary is counted but flagged by role)."""
    return len({origin(d) for d in docs})


def relation(a, b):
    """How do two documents relate? same_document | same_origin | other_edition | independent."""
    if a == b:
        return "same_document"
    oa, ob = origin(a), origin(b)
    if oa == ob:
        return "same_origin"
    if SERIES.get(oa) and SERIES.get(oa) == SERIES.get(ob):
        return f"other_edition ({EDITION[oa]} vs {EDITION[ob]})"
    return "independent"


if __name__ == "__main__":
    tests = [(["D02", "D03", "D18", "D01"], 1), (["D13", "D15", "D16", "D14"], 1), (["D06", "D08", "D09", "D12"], 1),
             (["D06", "D10"], 2), (["D02", "D04"], 2), (["D15", "D17"], 2)]
    for docs, want in tests:
        got = independent_sources(docs)
        print("OK " if got == want else "BAD", docs, "->", got, "independent source(s)")
    for a, b in [("D02", "D18"), ("D02", "D04"), ("D06", "D10"), ("D08", "D06"), ("D15", "D17")]:
        print(f"{a} vs {b}: {relation(a, b)}")
    missing = {f"D{i:02d}" for i in range(1, 19)} - set(ORIGIN)
    print("documents without origin:", missing or "none")