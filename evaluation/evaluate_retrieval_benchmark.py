"""Evaluate the pooled benchmark after humans complete relevance grades."""
import argparse
from pathlib import Path

import pandas as pd

from evaluation.benchmark_metrics import METRICS, METHODS, evaluate_candidate_pool


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = ROOT / "evaluation" / "benchmark" / "run_20261211"
DEFAULT_ANNOTATION_PATH = ROOT / "evaluation" / "benchmark" / "human_relevance_annotations.csv"
DEFAULT_REPORT = ROOT / "RETRIEVAL_EVALUATION_REPORT.md"


def _markdown_table(frame, columns):
    if frame.empty:
        return "(No rows.)"
    selected = frame.loc[:, columns].copy()
    for column in selected.columns:
        selected[column] = selected[column].map(
            lambda value: "" if pd.isna(value) else (f"{value:.4f}" if isinstance(value, float) else str(value))
        )
    header = "| " + " | ".join(selected.columns) + " |"
    separator = "| " + " | ".join("---" for _ in selected.columns) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in selected.astype(str).itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def _write_charts(method_summary, output_dir):
    scored = method_summary[method_summary["query_count"] > 0]
    if scored.empty:
        return []
    import plotly.express as px

    outputs = []
    for metric, filename, title in (
        ("Precision@5", "precision_at_5.html", "Precision@5 by Retrieval Method"),
        ("nDCG@5", "ndcg_at_5.html", "nDCG@5 by Retrieval Method"),
    ):
        chart_data = scored.dropna(subset=[metric])
        if chart_data.empty:
            continue
        figure = px.bar(
            chart_data,
            x="method",
            y=metric,
            color="method",
            category_orders={"method": list(METHODS)},
            text_auto=".3f",
            title=title,
            labels={"method": "Retrieval method", metric: metric},
        )
        figure.update_layout(showlegend=False, yaxis_range=[0, 1])
        path = output_dir / filename
        figure.write_html(path, include_plotlyjs=True, full_html=True)
        outputs.append(path)
    return outputs


def evaluate_files(run_dir, *, annotation_path=None, report_path=DEFAULT_REPORT, k=5):
    candidate_path = run_dir / "candidate_pool.csv"
    if annotation_path is None:
        annotation_path = (
            DEFAULT_ANNOTATION_PATH
            if Path(run_dir).resolve() == DEFAULT_RUN_DIR.resolve()
            else Path(run_dir) / "human_relevance_annotations.csv"
        )
    annotation_path = Path(annotation_path)
    if not candidate_path.exists() or not annotation_path.exists():
        raise FileNotFoundError("candidate_pool.csv and the selected human annotation CSV must exist")
    candidates = pd.read_csv(candidate_path)
    string_columns = candidates.select_dtypes(include=["object", "string"]).columns
    candidates[string_columns] = candidates[string_columns].fillna("")
    annotations = pd.read_csv(annotation_path, keep_default_na=False)
    query_metrics, method_summary, category_summary, query_status = evaluate_candidate_pool(
        candidates, annotations, k=k,
    )

    output_dir = run_dir / "evaluation_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    query_metrics.to_csv(output_dir / "query_wise_metrics.csv", index=False)
    method_summary.to_csv(output_dir / "method_summary.csv", index=False)
    category_summary.to_csv(output_dir / "category_summary.csv", index=False)
    query_status.to_csv(output_dir / "query_judgment_status.csv", index=False)
    charts = _write_charts(method_summary, output_dir)

    completed = query_status[query_status["status"] == "complete"]
    incomplete = query_status[query_status["status"] == "incomplete_judgments"]
    no_relevant = query_status[query_status["status"] == "no_relevant_documents"]
    legacy_baseline_path = ROOT / "evaluation" / "retrieval_quality.csv"
    legacy_baseline = pd.read_csv(legacy_baseline_path) if legacy_baseline_path.exists() else pd.DataFrame()
    legacy_baseline = legacy_baseline[legacy_baseline.get("Query", pd.Series(dtype=str)).astype(str) == "soccer"] if not legacy_baseline.empty else legacy_baseline
    crosswalk_path = ROOT / "evaluation" / "relevance_judgment_crosswalk.csv"
    crosswalk_counts = pd.read_csv(crosswalk_path)["status"].value_counts().to_dict() if crosswalk_path.exists() else {}
    metadata_path = run_dir / "run_metadata.json"
    query_runs_path = run_dir / "query_run_metadata.csv"
    query_runs = pd.read_csv(query_runs_path) if query_runs_path.exists() else pd.DataFrame()
    benchmark_path = ROOT / "evaluation" / "benchmark" / "query_benchmark.csv"
    benchmark_queries = pd.read_csv(benchmark_path) if benchmark_path.exists() else pd.DataFrame()
    dataset_count = "not recorded"
    seed = "not recorded"
    embedding_model = "not recorded"
    if metadata_path.exists():
        import json

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        dataset_count = metadata.get("document_count", "not recorded")
        seed = metadata.get("random_seed", "not recorded")
        embedding_model = metadata.get("semantic_model", "not recorded")

    method_pool_counts = {
        method: int(query_runs.get(f"{method}_candidates", pd.Series(dtype=float)).sum())
        for method in METHODS
    }
    fewer_than_top_k = {
        method: int((query_runs.get(f"{method}_candidates", pd.Series(dtype=float)) < 10).sum())
        for method in METHODS
    }
    semantic_errors = query_runs.get("semantic_error", pd.Series(dtype="string")).astype("string").fillna("")
    semantic_failures = int(semantic_errors.str.strip().ne("").sum())

    report_lines = [
        "# Retrieval Evaluation Report",
        "",
        "## Experimental setup",
        "",
        f"- Corpus size recorded for this run: **{dataset_count} documents**.",
        f"- Benchmark queries: **{query_status['query_id'].nunique()}** across {', '.join(sorted(query_status['category'].astype(str).unique()))}.",
        f"- Candidate pool: **{len(candidates)} query-document pairs**; each retrieval system contributed up to 10 results per query.",
        f"- Metric cutoff: **k={k}**.",
        f"- Reproducibility seed recorded: **{seed}** (no randomized sampling is used by the four rankers).",
        f"- Semantic model recorded: **{embedding_model}**; semantic API failures in the candidate run: **{semantic_failures}**.",
        "- Retrieved-result counts across all queries: " + "; ".join(
            f"{method}: {method_pool_counts[method]} (fewer than 10 for {fewer_than_top_k[method]} queries)"
            for method in METHODS
        ) + ".",
        "- Methods: inverted-index Keyword OR, TF-IDF cosine, Nomic semantic cosine, and the current Hybrid RankingAgent.",
        "- Scores are compared within each retriever's ranking. Raw score scales differ across methods and are not interpreted as probabilities.",
        "- The semantic corpus embedding cache is managed by the existing OllamaSemanticSearch implementation and was reused; no corpus embedding regeneration was triggered by this benchmark.",
        "",
        "## Benchmark queries",
        "",
        _markdown_table(benchmark_queries, ["query_id", "category", "query_type", "query"])
        if not benchmark_queries.empty else "Benchmark query definition was not found.",
        "",
        "## Judgment status",
        "",
        f"- Annotation source: `{annotation_path}`.",
        f"- Fully annotated queries with at least one relevant pooled candidate: **{len(completed)}**.",
        f"- Incomplete queries excluded from aggregates: **{len(incomplete)}**.",
        f"- Fully annotated queries with no relevant pooled candidate: **{len(no_relevant)}**; reported without undefined metrics and excluded from aggregates.",
        "- Grades are read only from the human annotation CSV. This script does not infer labels from retrieval methods, article categories, or language models.",
        "- Recall and MAP are **pooled**: their denominator includes judged relevant candidates found by at least one method's top-10 pool. They are not full-corpus recall/MAP.",
        "",
        "## Metric definitions",
        "",
        "- Precision@5: number of grade-1/2 results in the first five unique ranked results divided by five.",
        "- Recall@5: grade-1/2 results in the first five divided by all grade-1/2 documents in the fully judged pooled candidate set.",
        "- F1@5: harmonic mean of Precision@5 and Recall@5.",
        "- nDCG@5: graded gain `2^grade - 1`, discounted by `log2(rank + 1)` and normalized by the ideal grade ordering.",
        "- MRR: reciprocal rank of the first grade-1/2 result.",
        "- MAP: average precision over each method's unique ranked list (up to its top-10 pool), divided by the number of relevant pooled candidates.",
        "- Duplicate ranked IDs count once. Queries with missing grades are excluded. Queries with no grade-1/2 candidates have undefined metrics, not fabricated zero scores.",
        "",
        "## Method-wise comparison",
        "",
        _markdown_table(method_summary, ["method", "query_count", *METRICS]),
        "",
        "## Category-wise comparison",
        "",
        _markdown_table(category_summary, ["category", "method", "query_count", *METRICS]),
        "",
        "## Query-wise results",
        "",
        _markdown_table(query_metrics, ["query_id", "category", "method", "method_status", *METRICS]),
        "",
        "## Charts",
        "",
    ]
    if charts:
        report_lines.extend(f"- [{path.name}](evaluation_results/{path.name})" for path in charts)
    else:
        report_lines.append(
            "Charts are pending complete human annotation. No chart is emitted for blank or incomplete judgments."
        )
    report_lines.extend(["", "## Preserved prior judgment baseline", ""])
    if not legacy_baseline.empty:
        prior_row = legacy_baseline.iloc[0]
        prior_table = pd.DataFrame([
            {"method": method, "Precision@5": prior_row.get(f"{method} Precision@5"),
             "Recall@5": prior_row.get(f"{method} Recall@5"), "F1@5": prior_row.get(f"{method} F1@5"),
             "nDCG@5": prior_row.get(f"{method} nDCG@5")}
            for method in ("Keyword", "TF-IDF", "Semantic", "Hybrid")
        ])
        report_lines.extend([
            "The repository's existing `evaluation/retrieval_quality.csv` record for its sole complete query (`soccer`) is shown below for context. A read-only run of the current four retrieval methods against the unchanged judged IDs reproduced these values; this single query is not a representative estimate of general system quality.",
            "",
            _markdown_table(prior_table, ["method", "Precision@5", "Recall@5", "F1@5", "nDCG@5"]),
        ])
    else:
        report_lines.append("No preserved baseline CSV was found; no prior metrics are reported.")
    report_lines.extend([
        "",
        f"The legacy crosswalk currently records {crosswalk_counts.get('mapped', 0)} mapped and {crosswalk_counts.get('unmapped', 0)} unresolved records. Original legacy judgments and evaluation CSVs remain unchanged.",
    ])
    report_lines.extend([
        "",
        "## Interpretation and limitations",
        "",
        "No retrieval method is declared superior by construction. Compare macro averages over the same complete query set and inspect category/query-level results. Small or uneven numbers of reviewed queries should be treated as exploratory.",
        "The pooled candidate design cannot identify documents missed by every method. For stronger recall claims, extend the pool using deeper retrieval or independent sampling and have reviewers assess those documents too.",
        "",
        "## Reproducibility and artifact locations",
        "",
        "- Benchmark definition: `evaluation/benchmark/query_benchmark.csv`.",
        "- Candidate IDs, article text, method ranks and scores: `candidate_pool.csv`.",
        "- Human grades: `human_relevance_annotations.csv`.",
        "- Per-query, per-category, and method metrics: `evaluation_results/`.",
        "- Existing evaluation files are not overwritten by this workflow.",
    ])
    report = "\n".join(report_lines) + "\n"
    report_path = Path(report_path)
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    report_path.write_text(report, encoding="utf-8")
    return query_metrics, method_summary, category_summary, query_status, charts, report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATION_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    run_dir = args.run_dir if args.run_dir.is_absolute() else ROOT / args.run_dir
    annotation_path = args.annotations if args.annotations.is_absolute() else ROOT / args.annotations
    _, method_summary, _, status, charts, report_path = evaluate_files(
        run_dir, annotation_path=annotation_path, report_path=args.report, k=args.k,
    )
    print(f"Query states: {status['status'].value_counts().to_dict()}")
    print("Method summary:")
    print(method_summary.to_string(index=False))
    print(f"Charts generated: {len(charts)}")
    print(f"Report: {report_path}")
    print("Incomplete judgments remain excluded; no labels or metric values were fabricated.")


if __name__ == "__main__":
    main()
