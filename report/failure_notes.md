# Claim extraction: observed failure types (informal 15-claim checks, Dec 12)
1. Chart axis ticks and chart label lists are extracted as claims (D18 p233, p220).
2. "today" baseline dated with a later year (D18 p87: 1% today, labelled 2030); look-ahead window too short.
3. For "change" claims, the relative-time rule discards the end year (D18 p49).
4. Scenario cues are sentence-level; "In this case ... than in the Base Case" gets the wrong scenario (D18 p15).
5. Units not covered: "million tonnes"; numbers written as words ("four-fifths", "half").
6. HTML pages have page=1 for every claim, so citations are document-level only.
7. D18 supplies 64% of on-topic claims, so claim statistics are dominated by one report.

## Step 12-13 failure cases (dev queries, observed by running investigate.py / verify.py)
- "70 billion kWh" (D06 p12) is not parsed by the claim extractor; the 2014 study-revision explanation is a hand-curated rule.
- Range "2014-2016" gives the fact the year 2016; the 60 TWh figure is displayed with year 2016.
- Irrelevant facts pass the relevance filter (30 TWh server energy; 4 TWh search; 175 TWh gas growth).
- Gate false conflict: 415 TWh (global) vs 180 TWh (US only) because the US sentence also says "global total".
- 0.24 Wh appears twice (one with year 2025, one without): duplicate merge needs same year or None.
- Rounding agreement (0.3 vs 0.34 Wh) is silent, not listed as an explained difference.
- Scope rule labels the 0.14 / 0.06 Wh component figures and 0.34 Wh as "scope" (loose label).
- E05 and S01 (answerable) produce 0 facts, so the verifier abstains wrongly.
- Verifier: numeric-existence check rejects 30/30 value-corrupted claims but accepts 11/11/11 distractors (real numbers that answer another question). Word-overlap filter separates them only partly (correct 0.19-1.0, distractor 0.21-0.67), not adopted.
- Abstention threshold 4.5 is set from a 0.5-point gap with only 2 dev unanswerables: weak evidence; the test-split unanswerables are the real check.

## Test-split failure analysis (single held-out run; results/system_test_prefix.json = before fix, results/system_test.json = after fix)
BUG found through test failure analysis: the unit detector in investigate.py matched "Wh" inside the words "What" and "Which", so the unit filter kept only Wh facts and 8 queries produced 0 facts and abstained (E06, E07, E08, E14, E15, S03, T02, T06). Fixed with word boundaries (also in verify.py). After the fix the test split is no longer held-out; both numbers are reported.

Remaining problem cases after the fix (35 answerable + 6 unanswerable test queries):
1. Abstained because the best rerank score is below tau = 4.5 although the right page was retrieved: E10 (4.48), S07 (3.74), M08 (3.64), C07 (2.58), C08 (2.57). Long or compound questions get lower cross-encoder scores; tau was set from a 0.5-point gap between two dev unanswerables (U01 3.36, U02 4.26) and the lowest dev answerable (4.79).
2. Fact building loses a gold number: E08 (0.67 of numbers found), T06 (0.33), T09 (0.5: "1-2%" is read as 1% with year 2028), E15 (see 5).
3. Unanswerable answered: U05 (2040/2050 projection). No retrieved fact has the years 2040 or 2050, but the pipeline has no year-coverage check, so it prints unrelated figures (30%, 9%, 4 TWh).
4. Router: 16 of 35 non-unanswerable test queries routed to a different intent (9 of them to "lookup"). Keyword rules were designed on dev (100% there) and do not generalise (0.54 on test).
5. Real inconsistency inside the corpus (found via E15): D18 p205 says China accounts for 98% of gallium refining; D18 p17 and D02 say around 99% of refined supply. The gold label was corrected after the test run to accept both; test numbers were not rerun.
6. Numeric recall of the pipeline on test (0.60) is about equal to the BM25-top-3 baseline (0.63): the pipeline adds structure (independence counts, explained differences, abstention), not more recall.
7. Verifier: numeric-existence check rejects all value-corrupted claims (1.00) but accepts all distractors (0.00): a real number that answers a different question passes.
