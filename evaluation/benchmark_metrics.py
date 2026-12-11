"""Graded, pooled retrieval metrics and completeness checks for the human benchmark."""
import math

import pandas as pd


METHODS = ("keyword", "tfidf", "semantic", "hybrid")
METRICS = ("Precision@5", "Recall@5", "F1@5", "nDCG@5", "MRR", "MAP")
ANNOTATION_KEY = ("query_id", "document_id")


def _grade_value(value):
    if value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == "":
        return None
    try:
        numeric = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"relevance_grade must be a whole number in {{0, 1, 2}}, got {value!r}")
    if str(value).strip() not in {str(numeric), f"{numeric}.0"} or numeric not in {0, 1, 2}:
        raise ValueError(f"relevance_grade must be a whole number in {{0, 1, 2}}, got {value!r}")
    return numeric


def _unique_ids(document_ids):
    return list(dict.fromkeys(str(document_id) for document_id in document_ids))


def calculate_query_metrics(ranked_ids, graded_judgments, k=5):
    """Compute binary P/R/F1, graded nDCG, MRR, and AP for one fully judged pool.

    Recall and AP are pool-relative: their denominator contains the judged
    relevant candidates found by at least one of the compared systems.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    grades = {str(document_id): _grade_value(grade) for document_id, grade in graded_judgments.items()}
    if not grades:
        return {"status": "no_judgments", **{metric: None for metric in METRICS}}
    if any(grade is None for grade in grades.values()):
        return {"status": "incomplete_judgments", **{metric: None for metric in METRICS}}
    relevant_ids = {document_id for document_id, grade in grades.items() if grade > 0}
    if not relevant_ids:
        return {"status": "no_relevant_documents", **{metric: None for metric in METRICS}}

    unique_ranked = _unique_ids(ranked_ids)
    top_k = unique_ranked[:k]
    relevant_hits = [document_id for document_id in top_k if grades.get(document_id, 0) > 0]
    precision = len(relevant_hits) / k
    recall = len(relevant_hits) / len(relevant_ids)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    gains = {document_id: (2 ** grade) - 1 for document_id, grade in grades.items()}
    dcg = sum(gains.get(document_id, 0) / math.log2(rank + 2) for rank, document_id in enumerate(top_k))
    ideal_gains = sorted(gains.values(), reverse=True)[:k]
    ideal_dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal_gains))
    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0

    first_relevant_rank = next(
        (rank for rank, document_id in enumerate(unique_ranked, start=1) if document_id in relevant_ids),
        None,
    )
    mrr = 0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank

    relevant_seen = 0
    precision_sum = 0.0
    for rank, document_id in enumerate(unique_ranked, start=1):
        if document_id in relevant_ids:
            relevant_seen += 1
            precision_sum += relevant_seen / rank
    average_precision = precision_sum / len(relevant_ids)
    return {
        "status": "scored",
        "Precision@5": precision,
        "Recall@5": recall,
        "F1@5": f1,
        "nDCG@5": ndcg,
        "MRR": mrr,
        "MAP": average_precision,
    }


def _assert_unique_keys(frame, label):
    duplicate_mask = frame.duplicated(list(ANNOTATION_KEY), keep=False)
    if duplicate_mask.any():
        duplicates = frame.loc[duplicate_mask, list(ANNOTATION_KEY)].astype(str).to_dict("records")
        raise ValueError(f"{label} contains duplicate query_id/document_id rows: {duplicates[:5]}")


def evaluate_candidate_pool(candidate_pool, annotations, *, k=5, methods=METHODS):
    """Return query/category/method tables, excluding incomplete query pools."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    pool_required = {"query_id", "query", "query_category", "document_id"}
    annotation_required = {"query_id", "query", "document_id", "relevance_grade"}
    if not pool_required.issubset(candidate_pool.columns):
        raise ValueError(f"candidate pool must contain {sorted(pool_required)}")
    if not annotation_required.issubset(annotations.columns):
        raise ValueError(f"annotations must contain {sorted(annotation_required)}")
    pool = candidate_pool.copy()
    judged = annotations.copy()
    pool["query_id"] = pool["query_id"].astype(str)
    pool["document_id"] = pool["document_id"].astype(str)
    judged["query_id"] = judged["query_id"].astype(str)
    judged["document_id"] = judged["document_id"].astype(str)
    _assert_unique_keys(pool, "candidate pool")
    _assert_unique_keys(judged, "annotations")

    candidate_keys = set(zip(pool["query_id"], pool["document_id"]))
    annotation_keys = set(zip(judged["query_id"], judged["document_id"]))
    unexpected = annotation_keys - candidate_keys
    if unexpected:
        raise ValueError(f"annotations include documents outside the candidate pool: {sorted(unexpected)[:5]}")

    annotation_by_key = {
        (row.query_id, row.document_id): row.relevance_grade
        for row in judged.itertuples(index=False)
    }
    status_rows = []
    metric_rows = []
    for query_id, query_pool in pool.groupby("query_id", sort=True):
        query_id = str(query_id)
        candidate_ids = _unique_ids(query_pool["document_id"])
        grade_map = {
            document_id: _grade_value(annotation_by_key.get((query_id, document_id)))
            for document_id in candidate_ids
        }
        unjudged_count = sum(grade is None for grade in grade_map.values())
        if unjudged_count:
            query_status = "incomplete_judgments"
            reason = f"{unjudged_count} of {len(candidate_ids)} pooled candidates are unjudged"
        elif not any(grade > 0 for grade in grade_map.values()):
            query_status = "no_relevant_documents"
            reason = "all pooled candidates were judged irrelevant"
        else:
            query_status = "complete"
            reason = "all pooled candidates were judged and at least one is relevant"
        query_info = query_pool.iloc[0]
        status_rows.append({
            "query_id": query_id,
            "query": query_info["query"],
            "category": query_info["query_category"],
            "pool_size": len(candidate_ids),
            "judged_count": len(candidate_ids) - unjudged_count,
            "relevant_count": sum(grade > 0 for grade in grade_map.values() if grade is not None),
            "status": query_status,
            "reason": reason,
        })

        for method in methods:
            row = {
                "query_id": query_id,
                "query": query_info["query"],
                "category": query_info["query_category"],
                "method": method,
                "query_status": query_status,
                "method_status": query_status,
                "candidate_pool_size": len(candidate_ids),
                **{metric: None for metric in METRICS},
            }
            if query_status == "complete":
                error_column = {"semantic": "semantic_error", "hybrid": "hybrid_semantic_error"}.get(method)
                semantic_error = (
                    query_pool[error_column].fillna("").astype(str).str.strip().ne("").any()
                    if error_column and error_column in query_pool.columns else False
                )
                if semantic_error:
                    row["method_status"] = "semantic_unavailable"
                else:
                    rank_column = f"{method}_rank"
                    if rank_column not in query_pool.columns:
                        raise ValueError(f"candidate pool is missing ranking column {rank_column!r}")
                    ranked = query_pool.dropna(subset=[rank_column]).sort_values(
                        [rank_column, "document_id"], kind="mergesort"
                    )["document_id"].astype(str).tolist()
                    metrics = calculate_query_metrics(ranked, grade_map, k=k)
                    row.update({metric: metrics[metric] for metric in METRICS})
                    row["method_status"] = metrics["status"]
            metric_rows.append(row)

    query_metrics = pd.DataFrame(metric_rows)
    query_status = pd.DataFrame(status_rows)
    valid = query_metrics[query_metrics["method_status"] == "scored"]
    if valid.empty:
        method_summary = pd.DataFrame([
            {"method": method, "query_count": 0, **{metric: None for metric in METRICS}}
            for method in methods
        ])
        category_summary = pd.DataFrame([
            {"category": category, "method": method, "query_count": 0, **{metric: None for metric in METRICS}}
            for category in sorted(pool["query_category"].astype(str).unique())
            for method in methods
        ])
    else:
        method_summary = valid.groupby("method", as_index=False, sort=False).agg(
            query_count=("query_id", "nunique"),
            **{metric: (metric, "mean") for metric in METRICS},
        )
        method_summary = (
            method_summary.set_index("method").reindex(methods).rename_axis("method").reset_index()
        )
        method_summary["query_count"] = method_summary["query_count"].fillna(0).astype(int)
        categories = sorted(pool["query_category"].astype(str).unique())
        category_summary = valid.groupby(["category", "method"], as_index=False, sort=True).agg(
            query_count=("query_id", "nunique"),
            **{metric: (metric, "mean") for metric in METRICS},
        )
        full_grid = pd.MultiIndex.from_product(
            [categories, methods], names=["category", "method"]
        ).to_frame(index=False)
        category_summary = full_grid.merge(category_summary, on=["category", "method"], how="left")
        category_summary["query_count"] = category_summary["query_count"].fillna(0).astype(int)
    return query_metrics, method_summary, category_summary, query_status
