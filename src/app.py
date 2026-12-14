"""WattTrace demo app. Run: OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE TOKENIZERS_PARALLELISM=false streamlit run src/app.py"""
import json
from pathlib import Path

import streamlit as st

from investigate import investigate, render
from rerank import RerankRetriever
from verify import TAU, abstain, check

st.set_page_config(page_title="WattTrace", layout="wide")


@st.cache_resource(show_spinner="Loading indexes and models ...")
def load():
    R = RerankRetriever()
    R.sync()
    return R


EXAMPLES = [
    "What was US data centre electricity use in 2014: 58, 60 or 70 TWh?",
    "How much energy does a median Gemini text prompt use: 0.24 Wh or 0.10 Wh?",
    "How much energy does a typical ChatGPT query use: 0.3 Wh or 0.34 Wh?",
    "How much electricity did data centres use worldwide in 2024: 415 TWh or about 945 TWh?",
    "How much energy does a single Grok prompt use?",
]

st.title("WattTrace: reconciling conflicting AI energy claims")
st.caption("18 sources (IEA, LBNL, DOE/FEMP, CRS, Google, commentary). Answers cite the page; conflicts are checked for explanations before they are called conflicts.")
R = load()

with st.expander("Add a document (PDF, HTML or text) without rebuilding the system"):
    st.caption(f"Documents in the index: {len({c.split(':')[0] for c in R.chunks})}. "
               "A new file is text-extracted, checked for duplicates (SHA-256 and MinHash), its numeric claims are extracted, "
               "and only its chunks are added to the BM25 and dense indexes.")
    up = st.file_uploader("Choose a file", type=["pdf", "html", "htm", "txt"])
    if up is not None and st.button("Add to corpus"):
        from add_doc import add_uploaded
        try:
            with st.spinner("Extracting text, checking duplicates, extracting claims, updating indexes ..."):
                info = add_uploaded(up.name, up.getvalue(), R)
            if info["indexed"]:
                st.success("Added as " + info["doc_id"])
            else:
                st.warning("Not indexed: " + info["duplicate"])
            st.json(info)
            st.session_state.pop("result", None)
        except Exception as e:
            st.error(str(e))
    uploaded = sorted({c.split(":")[0] for c in R.chunks if c.startswith("U")})
    if uploaded:
        rm = st.selectbox("Remove an uploaded document", uploaded)
        if st.button("Remove"):
            from add_doc import remove_uploaded
            remove_uploaded(rm, R)
            st.session_state.pop("result", None)
            st.rerun()

choice = st.selectbox("Example questions", ["(type your own below)"] + EXAMPLES)
query = st.text_input("Question", value="" if choice.startswith("(") else choice)

if st.button("Investigate", type="primary") and query.strip():
    from selfcheck import investigate_with_retry
    st.session_state["result"] = investigate_with_retry(query.strip(), R)

res = st.session_state.get("result")
if res:
    why = abstain(res)
    if why:
        st.warning(f"The system abstains: {why}. The evidence below is weak and should not be treated as an answer.")
    t1, t2, t3, t4 = st.tabs(["Answer (5 parts)", "How it was found", "Check a claim", "Evaluation results"])
    with t1:
        text = render(res)
        st.text(text if isinstance(text, str) else "\n".join(text))
    with t2:
        st.write("Routed intent:", res["intent"])
        st.write("Sub-queries:", res["sub_queries"] or "none (single question)")
        st.write("Best reranker score:", None if res["top_rerank"] is None else round(res["top_rerank"], 2), f"(abstain below {TAU})")
        st.write("Facts extracted:", len(res["facts"]))
        st.write("Extra retrieval pass before deciding:", "yes (wider pool, more chunks)" if res.get("retries") else "not needed")
    with t3:
        st.write("Type a value from an answer and see whether the retrieved evidence contains it.")
        c1, c2 = st.columns(2)
        v = c1.number_input("Value", value=0.0, format="%.3f")
        u = c2.selectbox("Unit", ["TWh", "GWh", "MWh", "kWh", "Wh", "GW", "MW", "Mt", "mL", "%"])
        if v == 0:
            st.info("Enter a non-zero value to check it.")
        else:
            st.write("Verdict:", check({"value": v, "unit": u}, res["facts"]))
        st.caption("supported = this number is in the evidence; contradicted = same unit but other numbers only; unsupported = unit not in the evidence. "
                   "Limit: the check cannot tell whether a real number answers a different question (distractor test: 0% rejected).")
    with t4:
        for name in ("system_dev", "system_test_prefix", "system_test"):
            f = Path("results") / f"{name}.json"
            if f.exists():
                st.write(name)
                st.json(json.load(open(f))["summary"], expanded=False)
        st.caption("system_test_prefix = single held-out run; system_test = after a unit-regex bug fix (no longer held-out).")

st.divider()
st.subheader("Compare retrieval strategies")
st.caption("Runs the question in the box above through each method and shows the top results, so you can see where they differ. "
           "bm25 = lexical (from scratch), dense = MiniLM embeddings + FAISS, hybrid = both fused with reciprocal rank fusion, adaptive = the same fusion with weights chosen from the query (exact terms favour BM25, plain questions favour dense, years boost chunks that contain them), rerank = hybrid top 30 re-scored by a cross-encoder.")
k_show = st.slider("Results per method", 3, 8, 5)
if st.button("Compare methods") and query.strip():
    import time
    cols = st.columns(5)
    for col, method in zip(cols, ["bm25", "dense", "hybrid", "adaptive", "rerank"]):
        t0 = time.time()
        hits = R.search(query.strip(), method=method, k=k_show)
        ms = (time.time() - t0) * 1000
        with col:
            st.markdown(f"**{method}**  ({ms:.0f} ms)")
            for h in hits:
                st.markdown(f"`{h['doc_id']} p{h['page']}`  score {h['score']:.2f}")
                st.caption(h["text"][:220] + " ...")
