"""Load and evaluate current human benchmark annotations for the dashboard."""
from pathlib import Path

import pandas as pd

from evaluation.annotation_workflow import load_annotations
from evaluation.benchmark_metrics import evaluate_candidate_pool


def load_benchmark_dashboard_data(candidate_pool_path, annotation_path, query_path):
    """Read current files on each call so saved reviewer grades appear immediately."""
    candidate_pool_path = Path(candidate_pool_path)
    annotation_path = Path(annotation_path)
    query_path = Path(query_path)
    candidates = pd.read_csv(candidate_pool_path, keep_default_na=False)
    annotations = load_annotations(annotation_path)
    queries = pd.read_csv(query_path, keep_default_na=False)
    query_metrics, method_summary, category_summary, evaluated_status = evaluate_candidate_pool(
        candidates, annotations,
    )

    status_by_id = evaluated_status.set_index("query_id").to_dict("index")
    status_rows = []
    for query in queries.itertuples(index=False):
        query_id = str(query.query_id)
        current = status_by_id.get(query_id)
        if current is None:
            status_rows.append({
                "query_id": query_id,
                "query": str(query.query),
                "category": str(query.category),
                "pool_size": 0,
                "judged_count": 0,
                "relevant_count": 0,
                "status": "incomplete_judgments",
                "reason": "no candidate pool is available for this benchmark query",
            })
        else:
            status_rows.append(current)
    query_status = pd.DataFrame(status_rows)

    grade_mask = annotations["relevance_grade"].isin(["0", "1", "2"])
    candidate_keys = set(zip(candidates["query_id"].astype(str), candidates["document_id"].astype(str)))
    valid_graded_keys = {
        (str(row.query_id), str(row.document_id))
        for row in annotations.loc[grade_mask].itertuples(index=False)
    }
    graded_count = len(candidate_keys & valid_graded_keys)
    fully_judged_count = int(query_status["status"].isin(["complete", "no_relevant_documents"]).sum())
    incomplete_count = len(queries) - fully_judged_count
    total_candidates = len(candidate_keys)

    return {
        "query_count": len(queries),
        "candidate_count": len(candidates),
        "fully_judged_count": fully_judged_count,
        "eligible_query_count": int(query_status["status"].eq("complete").sum()),
        "incomplete_count": incomplete_count,
        "graded_count": graded_count,
        "annotation_percentage": (100.0 * graded_count / total_candidates) if total_candidates else 0.0,
        "query_metrics": query_metrics,
        "method_summary": method_summary,
        "category_summary": category_summary,
        "query_status": query_status,
    }
