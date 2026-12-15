# WattTrace: reconciling conflicting AI energy claims

Multi-document investigation system for the NLP examination (WS2026), domain: **Sustainability / AI energy use**.
Question in, five-part answer out: supported facts, conflicts, explained differences and inferences, missing information, uncertainty, all with page citations.

## What it does
1. **Document processing**: 18 public sources (IEA Energy and AI 2025 and the 2026 update, LBNL 2024 report, DOE/FEMP, CRS, Google's Gemini energy paper and blog, commentary). Text extraction, metadata in SQLite, near-duplicate detection (MinHash), claim extraction (numbers, units, years).
2. **Adaptive retrieval**: BM25 written from scratch (checked against `rank_bm25`), dense (MiniLM + FAISS), hybrid (reciprocal rank fusion), cross-encoder reranker, and a rule-based router that also sets the fusion weights per query (`adaptive` method).
3. **Transformer tasks**: dense bi-encoder retrieval, cross-encoder reranking, and an NLI model (`cross-encoder/nli-deberta-v3-xsmall`) fine-tuned on synthetic claim pairs and compared with a rule baseline and the pretrained model.
4. **Multi-step retrieval**: rule-based question decomposition into sub-queries.
5. **Conflict handling**: a comparability gate that explains differences (rounding, period, scope, component vs total, edition revision, study revision) before calling something a conflict; a source-independence map so two reports from the same origin do not count as two confirmations.
6. **Verification and abstention**: abstains when the best reranker score is below a threshold or no usable fact exists; a numeric claim checker; one wider retrieval pass is tried before abstaining (`src/selfcheck.py`).
7. **App**: Streamlit demo (`src/app.py`).

## Architecture

```mermaid
flowchart TD
    subgraph OFF["Offline: processing (once)"]
        A["18 public documents<br/>PDF / HTML / XML"] --> B["Extract text<br/>PyMuPDF, BeautifulSoup"]
        B --> C["Near-duplicate check<br/>MinHash"]
        C --> D["Claim extraction<br/>regex + spaCy"]
        C --> E["Chunks: 200 words, 40 overlap"]
        D --> F[("SQLite<br/>docs, claims, chunks, relations")]
        E --> F
    end
    subgraph ON["Online: 7 stages per question"]
        Q["1. Ask: user question"] --> R["2. Route<br/>rule-based router"]
        R --> S["3. Retrieve<br/>BM25 + dense MiniLM + FAISS, RRF, cross-encoder rerank"]
        S --> X["4. Extract facts<br/>number, unit, year, source"]
        X --> G["5. Compare<br/>comparability gate + source independence"]
        G --> V["6. Verify<br/>threshold 4.5, retry once"]
        V --> O["7. Answer: five parts with sources"]
    end
    F --> S
    O --> UI["Streamlit app<br/>Answer, How it was found, Check a claim, Evaluation"]
```

## Setup
```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Python 3.13 on macOS (Apple M1) was used.

## IMPORTANT: run command on Apple Silicon
Torch plus FAISS crashed (segfault) with default threading. All scripts that load models were run single-threaded:
```
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false python src/<script>.py
```
All reported latencies are single-threaded.

## Data (not redistributed)
Raw documents are not included. `data/urls.csv` lists every source (title, publisher, URL, date accessed, licence/terms). To rebuild the corpus:
```
python download_data.py            # downloads 17 of the 18 sources listed in data/urls.csv
```
Source D18 (the current IEA *Energy and AI* PDF) has no stable URL: open https://www.iea.org/reports/energy-and-ai, use the **Download PDF** button and save the file as `data/raw/pdf/D18.pdf`. The copy used here was last modified 2026-01-22 (SHA-256 starts with `3956b80152d4aac6`); IEA may replace the file, in which case page numbers in the gold evidence for D18 can shift.
Then run, in this order (each script has a docstring with its options):
```
python src/extract.py              # text per page -> data/processed
python src/metadata.py             # SQLite metadata
python src/dedup.py                # near-duplicate check
python src/classify.py             # document-type classifier (weak baseline)
python src/claims.py               # numeric claims table
python src/chunking.py 200 40      # chunk config w200_o40 (also 100 20 and 400 80 for the experiment)
```
A fresh clone rebuilt with exactly these steps (plus the manual D18 download) reproduces the dev retrieval table below to the last digit (checked 2026-12-13; 1,117 chunks after `dedup.py` marks D01 and D14 as duplicates of D18 and D15).

Indexes are built automatically on first use (`Retriever.sync()`). Model files and raw data are git-ignored.

## Fine-tuned NLI model (not included)
The fine-tuned model (`models/nli_ft`, a few hundred MB) is git-ignored. Recreate it with
```
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false python src/train_nli.py   # about 9 minutes on CPU
```
Or download the trained model (zip, about 250 MB): https://drive.google.com/file/d/1JlnblOhO-qlz6xZKeXKLZGo6-mKHSVC9/view?usp=sharing and unzip it into `models/` so that the folder `models/nli_ft` exists (`unzip nli_ft.zip -d models/`).

The training data (synthetic claim pairs) is generated from the processed corpus, so the data steps above must have run first. The retrieval, abstention and app parts do not need this model.

## Configuration (fixed choices)
| Part | Setting |
|---|---|
| Chunking | sentence-aware, 200 words, 40 overlap (`w200_o40`, 1,117 chunks) |
| BM25 | from scratch, k1 = 1.5, b = 0.75 |
| Dense model | `sentence-transformers/all-MiniLM-L6-v2` + FAISS flat inner-product index |
| Fusion | reciprocal rank fusion, k = 60; adaptive weights 2:1 (lexical) or 1:2 (semantic), year boost 1.5 |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, pool of 30 hybrid candidates |
| Retrieval depth | 8 chunks per question, 3 per sub-query; retry pass: pool 60, 16 and 6 chunks |
| Abstention | best reranker score below 4.5, or no usable fact |
| NLI | `cross-encoder/nli-deberta-v3-xsmall` fine-tuned 3 epochs, batch 16, learning rate 3e-5 |
| Dedup | 5-word shingles, 128 MinHash permutations, near duplicate at Jaccard 0.7, excerpt at containment 0.75 |

## Evaluation data
`data/eval/queries_draft.json`: 63 queries (exact, semantic, temporal, relationship, multihop, conflict, unanswerable), with gold answers and gold evidence pages. Split: dev 22, test 41. Unanswerable queries were checked for absence in the corpus. `data/eval/friend_results.json` records an independent reading check (one annotator).

## Reproduce the results
```
python src/evaluate.py dev                # retrieval table (bm25 / dense / hybrid / rerank)
python src/exp_chunks.py                  # experiment 1: chunk size
python src/exp_pool.py                    # experiment 2: reranker pool size
python src/train_nli.py                   # fine-tune NLI (about 9 minutes on CPU)
python src/eval_nli_natural.py            # NLI on 61 hand-labelled natural pairs
python src/eval_perturbed.py              # conflict recall on perturbed pairs
python src/conflicts.py --with-nli        # gate false-conflict rate
python src/eval_decompose.py              # ablation: decomposition on/off
python src/verify.py                      # verifier test on dev
python src/exp_adaptive.py                # adaptive fusion weights vs fixed hybrid (dev)
python src/exp_index.py                   # exact vs HNSW vs IVF index (real + synthetic)
python src/exp_embed.py                   # embedding model and size (MiniLM, bge-small, mpnet)
python src/eval_retry.py                  # wider retrieval pass before abstaining (dev and test)
python src/gold_check.py show             # print gold answers with source sentences for manual checking
python src/eval_system.py dev             # end-to-end on dev
python src/eval_system.py test            # end-to-end on test: run ONCE (see below)
```
Single question from the command line: `python src/investigate.py "your question"`.
App: `streamlit run src/app.py` (with the environment variables above). It lets you ask a question (five-part answer with page references), compare BM25, dense, hybrid and rerank side by side with timings, check a claimed value against the evidence, and upload a PDF, HTML or text file. An uploaded file is added to the running system without a rebuild (`src/add_doc.py`): text extraction, duplicate check (SHA-256 and MinHash), claim extraction, and an update of the BM25 and dense indexes for that document only. Uploaded documents are numbered U01, U02 ... and can be removed again. Command-line test: `python src/add_doc.py FILE "question"` and `python src/add_doc.py --remove U01`.

## Main results (honest summary)
Retrieval, dev split, 20 answerable queries (labels corrected for duplicate pages):

| method | S@1 | S@5 | MRR | latency/query |
|---|---|---|---|---|
| BM25 | 0.40 | 0.95 | 0.61 | 1 ms |
| dense | 0.25 | 0.85 | 0.42 | 10 ms |
| hybrid (RRF) | 0.50 | 0.95 | 0.65 | 11 ms |
| rerank | 0.55 | 1.00 | 0.71 | 700 ms |

Retrieval, test split, 35 answerable queries (run once, code unchanged):

| method | S@1 | S@5 | MRR | latency/query |
|---|---|---|---|---|
| BM25 | 0.54 | 0.83 | 0.68 | 1 ms |
| dense | 0.31 | 0.60 | 0.44 | 10 ms |
| hybrid (RRF) | 0.54 | 0.86 | 0.67 | 11 ms |
| rerank | 0.60 | 0.83 | 0.71 | 716 ms |

On unseen queries the reranker's S@5 of 1.00 on dev did not carry over (0.83); BM25 is as good at S@5.

End-to-end (numeric recall of gold numbers; BM25 top-3 chunks as baseline):

| split | system | baseline | false abstention | abstains on unanswerable | router accuracy |
|---|---|---|---|---|---|
| dev (tuned on) | 0.93 | 0.57 | 0.00 | 2/2 | 1.00 |
| test, single held-out run (before bug fix) | 0.41 | 0.63 | 0.37 | 6/6 | 0.54 |
| test after a unit-regex bug fix (no longer held-out) | 0.60 | 0.63 | 0.14 | 5/6 | 0.54 |

Read these as: the pipeline does **not** recover more numbers than plain BM25 on unseen queries; its value is structure (independence counts, explained differences, abstention). The router does not generalise beyond the dev set. Details, failure cases and the bug are in `report/failure_notes.md`.

## Further experiments (dev, 20 answerable queries; details in the report, Sections 3, 6, 7)
- Adaptive fusion weights: S@1 0.50 to 0.60 and MRR 0.65 to 0.71 before reranking, no change after reranking.
- Index: exact flat search is kept; HNSW and IVF only pay off at larger sizes (synthetic 33,510 vectors, latency and recall only).
- Embedding model: larger is not better; after reranking MiniLM, bge-small and mpnet-base are identical.
- Retry with a wider pool before abstaining: rescued no query (negative result).
- Gold answers: 34 of 55 answerable ones carry a recorded check (30 by the student against source sentences, 4 by search); one friend answered 14 more.

## Limitations that matter
- Context length was not varied: the system has no text generator.
- Gate rules and router rules were designed on dev data; dev numbers are optimistic.
- Only one annotator labelled the 61 natural NLI pairs (no real contradictions exist among them; every close pair was explained by rounding, year, scope or quantity). Fine-tuning improved recall on synthetic contradictions but not accuracy on natural pairs.
- The numeric claim checker accepts real numbers that answer a different question (distractor test: 0% rejected).
- One study-revision rule is hand-curated from reading one page.
- Abstention threshold (4.5) was chosen from two dev unanswerable queries.

## Test-set discipline
The test split was used once for the headline numbers (`results/system_test_prefix.json`, checksums of the code in `results/code_checksums_before_test.txt`). A bug found through that run was fixed afterwards; those numbers are reported separately and labelled as no longer held-out. The E15 gold label was corrected after the run (corpus states both 98% and 99%); results were not rerun.

## AI usage
See `AI_USAGE.md` (summary) and `AI_USAGE_detailed_log.md` (step-by-step log of every AI-assisted step, what the assistant did, and what the student did and checked).

## Layout
```
data/urls.csv, download_data.py   source list and downloader
src/                              all code (pipeline, evaluation, experiments, app)
                                  (there are no Jupyter notebooks: every step is a runnable script)
data/eval, data/nli               evaluation queries, NLI training and labelled pairs
results/                          JSON results of every reported experiment
report/                           technical report (PDF) and failure_notes.md
AI_USAGE.md, AI_USAGE_detailed_log.md   AI usage declaration
```
