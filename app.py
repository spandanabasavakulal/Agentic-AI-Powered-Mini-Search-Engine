from datetime import datetime
from pathlib import Path
import time

import pandas as pd
import streamlit as st

from agents.answer_generation_agent import AnswerGenerationAgent
from agents.content_analysis_agent import ContentAnalysisAgent
from agents.document_retrieval_agent import DocumentRetrievalAgent
from agents.query_understanding_agent import QueryUnderstandingAgent
from agents.ranking_agent import RankingAgent
from agents.provider_config import get_gemini_api_key, get_provider
from dashboard.sections import (
    render_agent_monitoring,
    render_dataset_analysis,
    render_dataset_explorer,
    render_retrieval_evaluation,
    render_search_analytics,
)
from dashboard.annotation import render_human_annotation
from search_engine.inverted_index import InvertedIndex
from search_engine.semantic_search import OllamaSemanticSearch
from search_engine.tfidf_search import TFIDFSearch
from workflow.graph import build_workflow


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "ag_news_10000.csv"
BENCHMARK_PATH = ROOT / "evaluation" / "search_comparison.csv"
EVALUATION_PATH = ROOT / "evaluation" / "retrieval_quality.csv"
ANNOTATION_PATH = ROOT / "evaluation" / "benchmark" / "human_relevance_annotations.csv"
BENCHMARK_CANDIDATE_PATH = ROOT / "evaluation" / "benchmark" / "run_20261211" / "candidate_pool.csv"
QUERY_BENCHMARK_PATH = ROOT / "evaluation" / "benchmark" / "query_benchmark.csv"
PAGES = [
    "AI News Search",
    "Dataset Analysis",
    "Search Analytics",
    "Retrieval Evaluation",
    "Agent Monitoring",
    "Dataset Explorer",
    "Human Relevance Annotation",
]


@st.cache_data
def _load_documents(dataset_path, modified_ns, file_size):
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    data = pd.read_csv(path).fillna("")
    required = {"document_id", "text", "category"}
    if not required.issubset(data.columns):
        raise ValueError(f"Dataset must contain columns: {', '.join(sorted(required))}")
    return data


def load_documents():
    stat = DATA_PATH.stat()
    # Cache the CSV by identity and modification time so Streamlit reruns do not
    # reread 10,000 rows, but a replaced dataset invalidates the cached frame.
    return _load_documents(str(DATA_PATH), stat.st_mtime_ns, stat.st_size)


@st.cache_resource
def load_search_workflow():
    data = load_documents()
    inverted_index = InvertedIndex()
    inverted_index.build_index(data)
    tfidf = TFIDFSearch()
    tfidf.build_index(data)
    graph = build_workflow(
        QueryUnderstandingAgent(),
        DocumentRetrievalAgent(data, inverted_index),
        RankingAgent(tfidf),
        ContentAnalysisAgent(),
        AnswerGenerationAgent(),
    )
    return inverted_index, tfidf, graph


def render_search_page(documents, workflow, minimum_relevance, semantic_enabled):
    st.title("AI News Search")
    st.caption(f"Search the AG News sample with keyword retrieval, TF-IDF, {get_provider().title()} embeddings, and five cooperating agents.")
    with st.form("search_form"):
        query = st.text_input("What news are you looking for?", placeholder="e.g., How are companies using artificial intelligence?")
        submitted = st.form_submit_button("Search news", type="primary", width="stretch")

    if submitted:
        if not query.strip():
            st.warning("Enter a search query to continue.")
        else:
            started = time.perf_counter()
            try:
                with st.spinner("Running the five-agent workflow..."):
                    result = workflow.invoke({
                        "query": query.strip(),
                        "minimum_relevance": minimum_relevance,
                        "semantic_enabled": semantic_enabled,
                        "status": [],
                        "errors": [],
                        "agent_telemetry": {},
                    })
                elapsed_ms = (time.perf_counter() - started) * 1000
                result["workflow_elapsed_ms"] = elapsed_ms
                st.session_state["last_search"] = result
                history = st.session_state.setdefault("search_history", [])
                history.append({
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "query": query.strip(),
                    "keyword candidates": len(result.get("keyword_candidate_ids", [])),
                    "relevant documents": len(result.get("retrieved_ids", [])),
                    "keyword retrieval (ms)": result.get("timings", {}).get("keyword", 0) * 1000,
                    "hybrid ranking (ms)": result.get("timings", {}).get("hybrid_ranking", 0) * 1000,
                    "workflow latency (ms)": elapsed_ms,
                })
                st.session_state["search_history"] = history[-50:]
            except Exception as error:
                st.error(f"Search workflow failed: {error}")

    result = st.session_state.get("last_search")
    if not result:
        st.info("Enter a query above to run the five-agent search workflow.")
        return

    st.subheader("Final answer")
    st.info(result.get("answer", "No answer was generated."))

    understanding = result.get("understanding", {})
    cards = st.columns(3)
    cards[0].metric("Intent", understanding.get("intent", "Unavailable"))
    cards[1].metric("Topic", understanding.get("topic", "Unavailable"))
    cards[2].metric("Relevant articles", len(result.get("retrieved_ids", [])))
    st.write("**Keywords:** " + (", ".join(understanding.get("keywords", [])) or "None extracted"))
    st.write("**Safe expanded query:** " + understanding.get("expanded_query", ""))
    query_context = understanding.get("query_context", {})
    if query_context:
        sports = ", ".join(query_context.get("sports", [])) or "not identified"
        aspects = ", ".join(query_context.get("required_aspects", [])) or "none specified"
        st.caption(
            f"Query context · sport: {sports} · competition scope: "
            f"{query_context.get('competition_scope', 'unspecified')} · requested evidence: {aspects}"
        )
    if understanding.get("model_expansion") and understanding["model_expansion"].casefold() != understanding.get("expanded_query", "").casefold():
        st.caption("The model's free-form expansion is shown for transparency and was not used for retrieval.")
    if understanding.get("used_fallback"):
        st.warning(f"{get_provider().title()} query understanding used its fallback.")

    st.subheader("Five-agent workflow status")
    st.markdown(" → ".join(result.get("status", [])))
    timings = result.get("timings", {})
    metrics = st.columns(3)
    metrics[0].metric("Keyword retrieval", f"{timings.get('keyword', 0) * 1000:.2f} ms")
    metrics[1].metric("Hybrid ranking", f"{timings.get('hybrid_ranking', 0) * 1000:.2f} ms")
    metrics[2].metric("Complete workflow", f"{result.get('workflow_elapsed_ms', 0):.1f} ms")
    if result.get("semantic_error"):
        st.warning(f"Semantic fallback: {result['semantic_error']}")
    for error in result.get("errors", []):
        st.error(error)

    st.subheader("Content analysis")
    st.write(result.get("analysis", "No analysis available."))
    st.subheader("Ranked retrieved articles")
    if not result.get("ranked_documents"):
        st.info("No sufficiently relevant articles found in the dataset.")
    for position, article in enumerate(result.get("ranked_documents", []), start=1):
        with st.expander(f"{position}. {article['document_id']} · {article['category']} · score {article['relevance_score']:.3f}"):
            st.write(article["text"])
            score_text = f"TF-IDF: {article['lexical_score']:.3f}"
            if article.get("semantic_score") is not None:
                score_text += f" · {get_provider().title()} semantic: {article['semantic_score']:.3f}"
            st.caption(score_text)
            st.write(article["relevance_explanation"])


st.set_page_config(page_title="Agentic Mini Search Engine", page_icon="📰", layout="wide")
st.markdown("""
<style>
.stApp {background: #f5f7fb;}
.block-container {padding-top: 1.6rem; max-width: 1400px;}
[data-testid="stMetric"] {background: white; padding: .85rem; border-radius: 12px; border: 1px solid #e7eaf0;}
div[data-testid="stSidebar"] {background: #eef2f8;}
h1, h2, h3 {color: #172554;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("Mini Search Engine")
    st.caption("AG News · Agentic IR dashboard")
    page = st.radio("Dashboard sections", PAGES, label_visibility="collapsed")
    st.divider()
    st.subheader("Retrieval settings")
    minimum_relevance = st.slider("Minimum relevance score", 0.0, 0.5, 0.10, 0.01)
    provider = get_provider()
    st.caption(f"LLM provider: **{provider.title()}**")
    if provider == "gemini" and not get_gemini_api_key():
        st.error("Gemini is selected, but GEMINI_API_KEY is missing. Add it to Streamlit Cloud Secrets or the local environment.")
    semantic_enabled = st.checkbox("Use semantic retrieval", value=OllamaSemanticSearch.enabled_by_default())
    st.caption("Scores are cosine-based ranking values, not probabilities.")

try:
    documents = load_documents()
    inverted_index, tfidf, workflow = load_search_workflow()
except Exception as error:
    st.error(f"Could not initialize the dashboard: {error}")
    st.info("Check the AG News CSV and installed project dependencies.")
    st.stop()

if page == "AI News Search":
    render_search_page(documents, workflow, minimum_relevance, semantic_enabled)
elif page == "Dataset Analysis":
    render_dataset_analysis(documents)
elif page == "Search Analytics":
    render_search_analytics(BENCHMARK_PATH, st.session_state.get("search_history", []))
elif page == "Retrieval Evaluation":
    render_retrieval_evaluation(
        EVALUATION_PATH,
        documents,
        candidate_pool_path=BENCHMARK_CANDIDATE_PATH,
        annotation_path=ANNOTATION_PATH,
        query_path=QUERY_BENCHMARK_PATH,
    )
elif page == "Agent Monitoring":
    render_agent_monitoring(st.session_state.get("last_search"))
elif page == "Dataset Explorer":
    render_dataset_explorer(documents)
elif page == "Human Relevance Annotation":
    render_human_annotation(ANNOTATION_PATH)

st.divider()
st.caption(f"AG News sample · {len(documents)} documents · Categories: World, Sports, Business, Sci/Tech · LLM provider: {get_provider().title()}")
