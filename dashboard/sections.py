from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from evaluation.judgment_validation import invalid_relevance_judgments
from evaluation.benchmark_dashboard import load_benchmark_dashboard_data
from evaluation.relevance_judgments import RELEVANCE_JUDGMENTS, COMPLETE_JUDGMENT_QUERIES
from search_engine.preprocessing import preprocess_text


CATEGORY_ORDER = ["World", "Sports", "Business", "Sci/Tech"]
BENCHMARK_ARTIFACT_UNAVAILABLE = (
    "The expanded human-judged benchmark candidate pool is unavailable in this deployment. "
    "Its run-specific files are generated locally and excluded from Git. Regenerate a candidate pool in a configured "
    "environment with `python -m evaluation.build_retrieval_benchmark`; a regenerated pool has blank grades and "
    "requires human annotation. The legacy soccer evaluation below uses its existing stored results."
)
CATEGORY_COLORS = {
    "World": "#3B82F6",
    "Sports": "#10B981",
    "Business": "#F59E0B",
    "Sci/Tech": "#8B5CF6",
}
PLOT_TEMPLATE = "plotly_white"
AGENT_SEQUENCE = [
    "Query Understanding Agent",
    "Document Retrieval Agent",
    "Ranking Agent",
    "Content Analysis Agent",
    "Answer Generation Agent",
]


def _section_header(title, description):
    st.title(title)
    st.caption(description)


def _plotly(fig, key):
    fig.update_layout(template=PLOT_TEMPLATE, margin=dict(l=12, r=12, t=45, b=12))
    st.plotly_chart(fig, width="stretch", key=key)


def render_dataset_analysis(documents):
    _section_header("Dataset Analysis", "Explore the AG News sample with charts computed from the CSV.")
    categories = documents["category"].value_counts().reindex(CATEGORY_ORDER, fill_value=0)
    article_lengths = documents["text"].fillna("").astype(str).str.split().str.len()
    word_counts = Counter(
        token
        for text in documents["text"].fillna("").astype(str)
        for token in preprocess_text(text)
    )
    total_words = int(article_lengths.sum())

    cards = st.columns(4)
    cards[0].metric("Total documents", f"{len(documents):,}")
    cards[1].metric("Categories", f"{documents['category'].nunique():,}")
    cards[2].metric("Total words", f"{total_words:,}")
    cards[3].metric("Average article length", f"{article_lengths.mean():.0f} words")

    counts_df = categories.rename_axis("Category").reset_index(name="Articles")
    left, right = st.columns(2)
    with left:
        st.subheader("Category proportions")
        pie = px.pie(counts_df, names="Category", values="Articles", hole=0.48,
                     color="Category", color_discrete_map=CATEGORY_COLORS)
        _plotly(pie, "category_pie")
    with right:
        st.subheader("Category distribution")
        bar = px.bar(counts_df, x="Category", y="Articles", text="Articles",
                     color="Category", color_discrete_map=CATEGORY_COLORS)
        bar.update_layout(showlegend=False, yaxis_title="Number of articles")
        _plotly(bar, "category_bar")

    left, right = st.columns(2)
    with left:
        st.subheader("Article length distribution")
        lengths = pd.DataFrame({"Words per article": article_lengths})
        histogram = px.histogram(lengths, x="Words per article", nbins=20,
                                 color_discrete_sequence=["#3B82F6"])
        histogram.update_layout(yaxis_title="Articles")
        _plotly(histogram, "length_histogram")
    with right:
        st.subheader("Most frequent words")
        top_words = word_counts.most_common(20)
        frequency_df = pd.DataFrame(top_words, columns=["Word", "Frequency"])
        frequency_df = frequency_df.sort_values("Frequency", ascending=True)
        frequency_chart = px.bar(frequency_df, x="Frequency", y="Word", orientation="h",
                                 color="Frequency", color_continuous_scale="Blues")
        frequency_chart.update_layout(coloraxis_showscale=False)
        _plotly(frequency_chart, "word_frequency")

    with st.expander("Category counts"):
        st.dataframe(counts_df, width="stretch", hide_index=True)


def render_search_analytics(benchmark_path, search_history):
    _section_header("Search Analytics", "Compare measured keyword and TF-IDF benchmark timings with searches run in this session.")
    benchmark_path = Path(benchmark_path)
    if not benchmark_path.exists():
        st.info("No benchmark results file exists yet. Run `python -m evaluation.compare_search` to create it.")
        benchmark = pd.DataFrame()
    else:
        benchmark = pd.read_csv(benchmark_path)

    expected = {"Query", "Keyword Results", "TF-IDF Results", "Keyword Time (ms)", "TF-IDF Time (ms)"}
    if expected.issubset(benchmark.columns) and not benchmark.empty:
        keyword_avg = benchmark["Keyword Time (ms)"].mean()
        tfidf_avg = benchmark["TF-IDF Time (ms)"].mean()
        metrics = st.columns(4)
        metrics[0].metric("Benchmark queries", len(benchmark))
        metrics[1].metric("Avg keyword latency", f"{keyword_avg:.3f} ms")
        metrics[2].metric("Avg TF-IDF latency", f"{tfidf_avg:.3f} ms")
        metrics[3].metric("Avg retrieval latency", f"{(keyword_avg + tfidf_avg) / 2:.3f} ms")

        st.subheader("Measured execution time by query")
        timing_long = benchmark.melt(
            id_vars="Query",
            value_vars=["Keyword Time (ms)", "TF-IDF Time (ms)"],
            var_name="Method",
            value_name="Execution time (ms)",
        )
        timing_chart = px.bar(timing_long, x="Query", y="Execution time (ms)", color="Method",
                              barmode="group", color_discrete_sequence=["#3B82F6", "#8B5CF6"])
        _plotly(timing_chart, "search_latency")

        st.subheader("Retrieved document counts")
        counts_long = benchmark.melt(
            id_vars="Query",
            value_vars=["Keyword Results", "TF-IDF Results"],
            var_name="Method",
            value_name="Retrieved documents",
        )
        count_chart = px.bar(counts_long, x="Query", y="Retrieved documents", color="Method",
                             barmode="group", color_discrete_sequence=["#10B981", "#F59E0B"])
        _plotly(count_chart, "retrieval_counts")
        with st.expander("Actual benchmark rows"):
            st.dataframe(benchmark, width="stretch", hide_index=True)
    elif not benchmark.empty:
        st.warning("The benchmark CSV exists but its columns do not match the expected search comparison format.")

    st.subheader("Searches in this session")
    if search_history:
        history = pd.DataFrame(search_history)
        if "timestamp" in history:
            history["timestamp"] = pd.to_datetime(history["timestamp"], errors="coerce")
        if "workflow latency (ms)" in history:
            latencies = history["workflow latency (ms)"].dropna()
            if not latencies.empty:
                st.metric("Average measured workflow latency", f"{latencies.mean():.1f} ms")
        st.dataframe(history.iloc[::-1], width="stretch", hide_index=True)
    else:
        st.caption("No searches have been run in this app session yet.")


def render_retrieval_evaluation(
    evaluation_path, documents=None, *, candidate_pool_path=None, annotation_path=None, query_path=None,
):
    _section_header(
        "Retrieval Evaluation",
        "The human-judged 20-query benchmark and legacy soccer evaluation are displayed independently.",
    )
    project_root = Path(__file__).resolve().parents[1]
    candidate_pool_path = candidate_pool_path or project_root / "evaluation" / "benchmark" / "run_20261211" / "candidate_pool.csv"
    annotation_path = annotation_path or project_root / "evaluation" / "benchmark" / "human_relevance_annotations.csv"
    query_path = query_path or project_root / "evaluation" / "benchmark" / "query_benchmark.csv"

    st.subheader("Human-judged retrieval benchmark")
    st.caption(
        "Graded metrics are computed from the 20-query pooled benchmark and the latest saved human annotations. "
        "Incomplete query pools are excluded; blank grades are never treated as irrelevant."
    )
    if not Path(candidate_pool_path).is_file():
        st.info(BENCHMARK_ARTIFACT_UNAVAILABLE)
        benchmark = None
    else:
        try:
            benchmark = load_benchmark_dashboard_data(candidate_pool_path, annotation_path, query_path)
        except FileNotFoundError as error:
            st.info(f"The expanded human-judged benchmark files are unavailable ({error}). {BENCHMARK_ARTIFACT_UNAVAILABLE}")
            benchmark = None
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Could not load the human-judged benchmark: {error}")
            benchmark = None

    if benchmark is not None:
        cards = st.columns(5)
        cards[0].metric("Benchmark queries", benchmark["query_count"])
        cards[1].metric("Candidate records", benchmark["candidate_count"])
        cards[2].metric("Fully judged queries", benchmark["fully_judged_count"])
        cards[3].metric("Incomplete queries", benchmark["incomplete_count"])
        cards[4].metric("Annotations complete", f"{benchmark['annotation_percentage']:.1f}%")
        st.caption(
            f"{benchmark['graded_count']}/{benchmark['candidate_count']} candidate records graded. "
            f"Eligible for metrics: {benchmark['eligible_query_count']} fully judged queries with at least one relevant article."
        )

        st.markdown("**Macro averages across eligible complete query pools**")
        summary = benchmark["method_summary"].rename(columns={"method": "Method", "query_count": "Eligible queries"})
        st.dataframe(summary, width="stretch", hide_index=True)
        if benchmark["eligible_query_count"]:
            st.caption(
                "Only one query pool is currently eligible. These results describe that query and do not establish "
                "general retrieval superiority."
                if benchmark["eligible_query_count"] == 1
                else f"Averages include {benchmark['eligible_query_count']} eligible query pools."
            )
            scored = benchmark["method_summary"].query("query_count > 0")
            chart_columns = st.columns(2)
            for column, metric, key in zip(chart_columns, ("Precision@5", "nDCG@5"), ("benchmark_p5", "benchmark_ndcg5")):
                with column:
                    chart = px.bar(
                        scored, x="method", y=metric, color="method", text_auto=".3f",
                        category_orders={"method": ["keyword", "tfidf", "semantic", "hybrid"]},
                        title=f"{metric} by retrieval method",
                    )
                    chart.update_layout(showlegend=False, yaxis_range=[0, 1])
                    _plotly(chart, key)
        else:
            st.info("No query pool is eligible for metrics yet. Fully judge every candidate in a query, including assigning 0 where appropriate.")

        with st.expander("Benchmark query judgment status"):
            st.dataframe(benchmark["query_status"], width="stretch", hide_index=True)
        with st.expander("Category-wise benchmark metrics"):
            st.dataframe(benchmark["category_summary"], width="stretch", hide_index=True)
        with st.expander("Query-wise benchmark metrics"):
            st.dataframe(benchmark["query_metrics"], width="stretch", hide_index=True)

    st.divider()
    st.subheader("Legacy relevance-judgment evaluation (soccer)")
    st.caption(
        "This section uses the pre-existing legacy soccer judgments and stored metrics only. "
        "It is separate from the 20-query human-annotated benchmark above."
    )
    _render_legacy_retrieval_evaluation(evaluation_path, documents)


def _render_legacy_retrieval_evaluation(evaluation_path, documents=None):
    if documents is not None:
        invalid = invalid_relevance_judgments(RELEVANCE_JUDGMENTS, documents["document_id"])
        if invalid:
            st.warning(
                "The saved evaluation metrics were produced for a different dataset and are hidden until the "
                "manual relevance judgments are reviewed for the active corpus."
            )
            st.caption("Judgments are preserved unchanged; no replacement labels were inferred.")
            invalid_rows = [
                {"Query": query, "Invalid judged IDs": ", ".join(ids)}
                for query, ids in invalid.items()
            ]
            st.dataframe(pd.DataFrame(invalid_rows), width="stretch", hide_index=True)
            return
    evaluation_path = Path(evaluation_path)
    if not evaluation_path.exists():
        st.info("No evaluation CSV exists yet. Run `python -m evaluation.retrieval_metrics` to calculate it.")
        return
    results = pd.read_csv(evaluation_path)
    if "Query" in results.columns:
        # Saved metrics for retired/partially crosswalked labels must not leak
        # into this dashboard as if they were valid for the active corpus.
        results = results[results["Query"].astype(str).isin(COMPLETE_JUDGMENT_QUERIES)]
    if results.empty:
        st.info("No saved metrics exist for the currently complete, content-verified judgments. Run `python -m evaluation.retrieval_metrics` after the semantic index is ready.")
        return
    st.caption(f"Showing {len(COMPLETE_JUDGMENT_QUERIES)} complete content-verified legacy query judgment(s); other legacy mappings remain unresolved.")

    metric_names = ["Precision@5", "Recall@5", "F1@5", "nDCG@5"]
    methods = ["Keyword", "TF-IDF", "Semantic", "Hybrid"]
    available = {
        method: {metric: f"{method} {metric}" for metric in metric_names
                 if f"{method} {metric}" in results.columns}
        for method in methods
    }
    available = {method: columns for method, columns in available.items() if columns}
    if not available:
        # Backward-compatible support for prior baseline-vs-hybrid CSV files.
        legacy_pairs = {
            "Before (keyword + TF-IDF)": {metric: f"Before {metric}" for metric in metric_names[:2]},
            "After (hybrid)": {metric: f"After {metric}" for metric in metric_names[:2]},
        }
        available = {
            method: {metric: column for metric, column in columns.items() if column in results.columns}
            for method, columns in legacy_pairs.items()
        }
        available = {method: columns for method, columns in available.items() if columns}
    if not available:
        st.warning("Evaluation CSV does not contain recognized Precision@5 and Recall@5 columns.")
        st.dataframe(results, width="stretch", hide_index=True)
        return

    average_rows = []
    for method, columns in available.items():
        row = {"Method": method}
        for metric, column in columns.items():
            row[metric] = results[column].mean()
        average_rows.append(row)
    st.subheader("Mean metrics over complete judgment pools")
    st.dataframe(pd.DataFrame(average_rows), width="stretch", hide_index=True)

    for metric in metric_names:
        columns = [column for values in available.values() for name, column in values.items() if name == metric]
        if not columns:
            continue
        st.subheader(f"{metric} comparison")
        plot_data = results.melt(id_vars="Query", value_vars=columns, var_name="Method", value_name=metric)
        for method, values in available.items():
            column = values.get(metric)
            if column:
                plot_data.loc[plot_data["Method"] == column, "Method"] = method
        _plotly(px.bar(plot_data, x="Query", y=metric, color="Method", barmode="group",
                       color_discrete_sequence=["#3B82F6", "#F59E0B", "#10B981", "#8B5CF6"]),
                f"{metric.lower().replace('@', '_')}_comparison")

    st.caption("Only complete content-verified query pools are included. See the judgment crosswalk for unresolved legacy labels.")
    st.dataframe(results, width="stretch", hide_index=True)


def render_agent_monitoring(result):
    _section_header("Agent Monitoring", "Runtime statuses and durations are populated only from an actual workflow execution.")
    telemetry = result.get("agent_telemetry", {}) if result else {}
    status_by_name = {name: telemetry.get(name, {}) for name in AGENT_SEQUENCE}

    st.subheader("Workflow execution sequence")
    st.markdown(" → ".join(AGENT_SEQUENCE))
    columns = st.columns(5)
    for column, name in zip(columns, AGENT_SEQUENCE):
        details = status_by_name[name]
        with column:
            st.markdown(f"**{name.replace(' Agent', '')}**")
            state = details.get("status", "not run")
            st.metric("Status", state.capitalize())
            duration = details.get("duration_ms")
            st.metric("Duration", f"{duration:.1f} ms" if duration is not None else "—")

    if not result:
        st.info("Run a search from AI News Search to populate real agent telemetry.")
        return

    st.subheader("Agent details")
    rows = []
    for name in AGENT_SEQUENCE:
        details = status_by_name[name]
        rows.append({
            "Agent": name,
            "Status": details.get("status", "not run"),
            "Duration (ms)": details.get("duration_ms"),
            "Details": details.get("details", ""),
            "Error": details.get("error", ""),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    with st.expander("Per-agent input/output diagnostics"):
        for name in AGENT_SEQUENCE:
            details = status_by_name[name]
            st.markdown(f"**{name}**")
            diagnostics = details.get("diagnostics")
            if diagnostics:
                st.json(diagnostics, expanded=False)
            else:
                st.caption("No diagnostics recorded for this agent.")
    if result.get("errors"):
        st.error("Workflow errors")
        for error in result["errors"]:
            st.write(f"- {error}")
    if result.get("semantic_error"):
        st.warning(f"Semantic retrieval fallback: {result['semantic_error']}")
    if result.get("understanding", {}).get("used_fallback"):
        st.warning("Query Understanding Agent used its local fallback; see the query page for the search terms it produced.")
    st.caption("Agent durations include the operation measured inside that node; they are not estimates.")


def render_dataset_explorer(documents):
    _section_header("Dataset Explorer", "Search, filter, and inspect the original AG News records.")
    controls = st.columns([1, 2])
    selected_category = controls[0].selectbox("Category", ["All categories", *CATEGORY_ORDER])
    search_text = controls[1].text_input("Search document text or ID", placeholder="Type a word, phrase, or DOC_###")

    filtered = documents.copy()
    if selected_category != "All categories":
        filtered = filtered[filtered["category"] == selected_category]
    if search_text.strip():
        needle = search_text.strip().casefold()
        match = (
            filtered["document_id"].astype(str).str.casefold().str.contains(needle, regex=False)
            | filtered["category"].astype(str).str.casefold().str.contains(needle, regex=False)
            | filtered["text"].astype(str).str.casefold().str.contains(needle, regex=False)
        )
        filtered = filtered[match]

    st.caption(f"Showing {len(filtered)} of {len(documents)} documents")
    table_columns = [column for column in ["document_id", "category", "label", "text"] if column in filtered.columns]
    st.dataframe(filtered[table_columns], width="stretch", hide_index=True, height=480)

    if not filtered.empty:
        selected_doc = st.selectbox("Inspect an article", filtered["document_id"].astype(str).tolist())
        article = filtered.loc[filtered["document_id"].astype(str) == selected_doc].iloc[0]
        with st.container(border=True):
            st.markdown(f"### {article['document_id']} · {article['category']}")
            if "label" in article.index:
                st.caption(f"Dataset label: {article['label']}")
            st.write(article["text"])
