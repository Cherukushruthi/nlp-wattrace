# AI Usage Declaration

**Author:** Shruthi Cheruku · **Project:** WattTrace: Reconciling Conflicting AI Energy Claims (Sustainability)

## Tools used
- **Claude (Anthropic):** Used as a coding, debugging, planning and drafting assistant.
- **Pretrained models:** `all-MiniLM-L6-v2` for dense retrieval, `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking, and `cross-encoder/nli-deberta-v3-xsmall` for NLI fine-tuning. spaCy was used for claim extraction.

## My own contributions
- Chose AI energy claims as the project topic after reviewing the proposed alternatives and checking available sources.
- Set up the environment, ran the pipeline on my machine, and investigated errors using real corpus data.
- Hand-checked two samples of 15 extracted claims and reviewed the unanswerable-query checks.
- Hand-labelled 61 real sentence pairs for NLI evaluation and reviewed 45 labels; four labels were changed in a later review, with the original labels retained.
- Read the source passage explaining the differences between the 58, 60 and 70 TWh figures and developed the corresponding rule from that evidence.
- Checked four reference answers against source sentences and arranged for a friend to check 14 questions against the passages.
- Read 20 further reference answers against the source sentences printed by a script (the assistant gave its own reading first and I confirmed it); two needed wording fixes. In total 24 of 55 answerable answers carry a recorded check.
- Ran retrieval, conflict-detection, verification and end-to-end evaluations. I preserved the results from before and after a test-discovered bug fix.
- Tested the Streamlit application and checked the technical report against the saved results.

## AI-generated components and how I verified them

| Component | AI assistance | Verification |
|---|---|---|
| Claim extraction and chunking | Initial implementation | Tested on real documents, hand-checked extracted claims and fixed a chunking bug |
| Retrieval and reranking | BM25, dense retrieval, hybrid ranking and reranking code | Compared BM25 scores against `rank_bm25` and ran retrieval evaluations |
| Evaluation set | Drafted 63 queries, reference answers and evidence pages | Checked source evidence, reviewed selected answers and arranged an independent reading check |
| NLI pipeline | Data preparation, training and evaluation scripts | Hand-labelled 61 real sentence pairs and compared model performance on real and perturbed pairs |
| Conflict detection and investigation | Rules for scope, time periods, numerical differences, decomposition and evidence selection | Tested real questions, investigated failures and refined rules |
| Verification and abstention | Claim-verification rules and evaluation scripts | Tested corrupted claims and checked reported counts against saved result files |
| Experiments and end-to-end evaluation | Experiment and evaluation scripts | Ran development and test evaluations and retained pre-fix and post-fix results |
| Further experiments | Scripts for adaptive fusion weights, flat vs HNSW vs IVF index, embedding model and size, and a retry step before abstaining | Ran each script, read the saved results and reported the negative ones (retry rescued nothing; larger embedding models did not help) |
| Application and report | Streamlit application, README and report draft | Tested the application and checked report figures against saved results |

## Significant prompts (summarised)
1. Plan the project from the assignment requirements and compare possible research topics.
2. Implement and debug claim extraction, chunking and retrieval on the source corpus.
3. Draft evaluation queries and identify potentially unanswerable questions.
4. Investigate missed or falsely detected numerical conflicts and improve the rules.
5. Develop the NLI, verification and abstention pipeline and evaluate its limitations.
6. Generate the application and technical-report draft using the saved experimental results.

## Corrections made to AI output
- Fixed claim-extraction errors involving years, numerical qualifiers and duplicate entities.
- Corrected a chunking bug that caused a crash and could lose text.
- Fixed a reranker crash using single-thread settings.
- Replaced an incorrectly classified unanswerable query after checking the corpus.
- Restricted rules that initially generated false conflicts and corrected year-pairing errors.
- Found and fixed a unit-detection bug after the test run; both pre-fix and post-fix results were retained.
- Corrected the wording of two reference answers (E11 date, S05 capacity vs data centres) after reading the source sentences.
- Corrected the E15 reference answer after checking that the IEA report gives both 98% and 99%.
- Corrected report authorship wording and a verifier count after checking the saved results.

## Known limitations
- The evaluation queries and reference answers were initially drafted by AI using the corpus. Their lexical overlap with evidence may favour BM25, and only a subset of answers received independent checking.
- Some conflict rules and thresholds were refined using development results. The resulting development performance is optimistic; the test results and subsequent corrections are reported separately.
- The adaptive fusion weights were measured on dev only; the retry step was measured on dev and, afterwards, on test (not held-out). Context length was not varied because the system has no text generator.
- The test-discovered bug fix and the post-test correction to E15 are disclosed rather than presented as part of the original frozen test run.

**Detailed record:** `AI_USAGE_detailed_log.md` contains the chronological prompts, corrections, tests and verification steps.
