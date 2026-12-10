from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from evaluation.judgment_validation import invalid_relevance_judgments
from evaluation.relevance_judgments import RELEVANCE_JUDGMENTS, COMPLETE_JUDGMENT_QUERIES
from search_engine.preprocessing import preprocess_text


CATEGORY_ORDER = ["World", "Sports", "Business", "Sci/Tech"]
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


def render_retrieval_evaluation(evaluation_path, documents=None):
    _section_header("Retrieval Evaluation", "Precision@5 and Recall@5 computed from the existing relevance judgments.")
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
    st.caption(f"Showing {len(COMPLETE_JUDGMENT_QUERIES)} complete content-verified query judgment(s); other legacy mappings remain unresolved.")

    metric_pairs = [
        ("Keyword", "Keyword Precision@5", "Keyword Recall@5"),
        ("TF-IDF", "TF-IDF Precision@5", "TF-IDF Recall@5"),
        ("Hybrid", "Hybrid Precision@5", "Hybrid Recall@5"),
    ]
    available = [(label, p_col, r_col) for label, p_col, r_col in metric_pairs
                 if p_col in results.columns and r_col in results.columns]
    if not available:
        # Backward-compatible view for the existing baseline-vs-hybrid CSV schema.
        legacy_pairs = [
            ("Before (keyword + TF-IDF)", "Before Precision@5", "Before Recall@5"),
            ("After (hybrid)", "After Precision@5", "After Recall@5"),
        ]
        available = [(label, p_col, r_col) for label, p_col, r_col in legacy_pairs
                     if p_col in results.columns and r_col in results.columns]
    if not available:
        st.warning("Evaluation CSV does not contain recognized Precision@5 and Recall@5 columns.")
        st.dataframe(results, width="stretch", hide_index=True)
        return

    average_rows = []
    for label, precision_col, recall_col in available:
        average_rows.extend([
            {"Method": label, "Metric": "Precision@5", "Score": results[precision_col].mean()},
            {"Method": label, "Metric": "Recall@5", "Score": results[recall_col].mean()},
        ])
    averages = pd.DataFrame(average_rows)
    cards = st.columns(len(available) * 2)
    for idx, row in enumerate(averages.itertuples(index=False)):
        cards[idx].metric(f"{row.Method} {row.Metric}", f"{row.Score:.3f}")

    st.subheader("Precision@5 comparison")
    precision_data = results.melt(id_vars="Query", value_vars=[p for _, p, _ in available],
                                  var_name="Method", value_name="Precision@5")
    precision_data["Method"] = precision_data["Method"].str.replace(" Precision@5", "", regex=False)
    _plotly(px.bar(precision_data, x="Query", y="Precision@5", color="Method", barmode="group",
                   color_discrete_sequence=["#3B82F6", "#F59E0B", "#10B981"]), "precision_comparison")

    st.subheader("Recall@5 comparison")
    recall_data = results.melt(id_vars="Query", value_vars=[r for _, _, r in available],
                               var_name="Method", value_name="Recall@5")
    recall_data["Method"] = recall_data["Method"].str.replace(" Recall@5", "", regex=False)
    _plotly(px.bar(recall_data, x="Query", y="Recall@5", color="Method", barmode="group",
                   color_discrete_sequence=["#3B82F6", "#F59E0B", "#10B981"]), "recall_comparison")

    st.caption("Scores are calculated against the project's manually maintained relevance judgments; these judgments are provisional.")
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
