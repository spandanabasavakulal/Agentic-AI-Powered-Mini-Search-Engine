"""Build a pooled candidate set and blank human-annotation template."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from agents.ranking_agent import RankingAgent
from search_engine.inverted_index import InvertedIndex
from search_engine.keyword_search import KeywordSearch
from search_engine.preprocessing import preprocess_text
from search_engine.semantic_search import OllamaSemanticSearch
from search_engine.tfidf_search import TFIDFSearch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUERY_PATH = ROOT / "evaluation" / "benchmark" / "query_benchmark.csv"
DEFAULT_OUTPUT_DIR = ROOT / "evaluation" / "benchmark" / "run_20261211"
DATA_PATH = ROOT / "data" / "raw" / "ag_news_10000.csv"
METHODS = ("keyword", "tfidf", "semantic", "hybrid")
ANNOTATION_COLUMNS = (
    "query_id", "query", "document_id", "document_text", "category",
    "relevance_grade", "reviewer_notes",
)
POOL_COLUMNS = (
    "query_id", "query", "query_category", "query_type", "document_id", "document_text", "category",
    "semantic_error", "hybrid_semantic_error", "hybrid_semantic_enabled",
    "keyword_rank", "keyword_score", "tfidf_rank", "tfidf_score", "semantic_rank", "semantic_score",
    "hybrid_rank", "hybrid_score", "hybrid_lexical_score", "hybrid_original_query_score",
    "hybrid_synonym_query_score", "hybrid_semantic_score", "hybrid_retrieval_method",
    "hybrid_relevance_explanation",
)


def _keyword_match_counts(query, inverted_index):
    terms = set(preprocess_text(query))
    counts = {}
    for term in terms:
        for document_id in inverted_index.index.get(term, set()):
            key = str(document_id)
            counts[key] = counts.get(key, 0) + 1
    return counts


def build_candidate_pool(documents, queries, *, semantic_engine=None, top_k=10, seed=42):
    """Retrieve identical queries using all four methods and merge their top-k pools."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    required_queries = {"query_id", "category", "query_type", "query"}
    if not required_queries.issubset(queries.columns):
        raise ValueError(f"query benchmark must contain {sorted(required_queries)}")
    if queries["query_id"].astype(str).duplicated().any():
        raise ValueError("query_id values must be unique")
    if queries["query"].astype(str).str.strip().eq("").any():
        raise ValueError("queries must not be blank")
    required_documents = {"document_id", "text", "category"}
    if not required_documents.issubset(documents.columns):
        raise ValueError(f"dataset must contain {sorted(required_documents)}")

    random.seed(seed)
    np.random.seed(seed)
    index = InvertedIndex()
    index.build_index(documents)
    keyword_engine = KeywordSearch(index)
    tfidf_engine = TFIDFSearch()
    tfidf_engine.build_index(documents)
    semantic_engine = semantic_engine or OllamaSemanticSearch()
    ranker = RankingAgent(tfidf_engine, semantic_engine)
    documents_by_id = {
        str(row.document_id): {"text": str(row.text), "category": row.category}
        for row in documents[["document_id", "text", "category"]].itertuples(index=False)
    }

    pool_rows = []
    query_run_rows = []
    for query_row in queries.itertuples(index=False):
        query_id = str(query_row.query_id)
        query = str(query_row.query)
        print(f"Building pool for {query_id}: {query}", flush=True)
        method_rows = {method: {} for method in METHODS}

        keyword_ids, keyword_seconds = keyword_engine.search(query, mode="OR")
        keyword_scores = _keyword_match_counts(query, index)
        for rank, document_id in enumerate(keyword_ids[:top_k], start=1):
            method_rows["keyword"][str(document_id)] = {
                "rank": rank, "score": float(keyword_scores.get(str(document_id), 0)),
            }

        tfidf_results, tfidf_seconds = tfidf_engine.search(query, top_k=top_k)
        for rank, item in enumerate(tfidf_results, start=1):
            method_rows["tfidf"][str(item["document_id"])] = {
                "rank": rank, "score": float(item["score"]),
            }

        semantic_scores = semantic_engine.score_documents(query, documents)
        semantic_error = semantic_engine.error or ""
        if semantic_scores is not None:
            semantic_top = sorted(
                semantic_scores.items(), key=lambda item: (-item[1], str(item[0]))
            )[:top_k]
            for rank, (document_id, score) in enumerate(semantic_top, start=1):
                method_rows["semantic"][str(document_id)] = {
                    "rank": rank, "score": float(score),
                }

        hybrid_semantic_enabled = semantic_scores is not None
        hybrid_result = ranker.rank(
            query,
            candidate_ids=keyword_ids,
            top_k=top_k,
            minimum_relevance=0.0,
            semantic_enabled=hybrid_semantic_enabled,
        )
        hybrid_semantic_error = semantic_error or hybrid_result.get("semantic_error") or ""
        if hybrid_semantic_enabled:
            for rank, item in enumerate(hybrid_result["ranked_documents"], start=1):
                method_rows["hybrid"][str(item["document_id"])] = {
                    "rank": rank,
                    "score": float(item["relevance_score"]),
                    "lexical_score": float(item["lexical_score"]),
                    "original_query_score": float(item["original_query_score"]),
                    "synonym_query_score": float(item["synonym_query_score"]),
                    "semantic_score": item["semantic_score"],
                    "retrieval_method": item["retrieval_method"],
                    "relevance_explanation": item["relevance_explanation"],
                }

        pooled_ids = set().union(*(set(method_rows[method]) for method in METHODS))
        first_ranks = {
            document_id: min(
                (method_rows[method].get(document_id, {}).get("rank", top_k + 1) for method in METHODS)
            )
            for document_id in pooled_ids
        }
        for document_id in sorted(pooled_ids, key=lambda item: (first_ranks[item], item)):
            source = documents_by_id[document_id]
            row = {
                "query_id": query_id,
                "query": query,
                "query_category": str(query_row.category),
                "query_type": str(query_row.query_type),
                "document_id": document_id,
                "document_text": source["text"],
                "category": source["category"],
                "semantic_error": semantic_error,
                "hybrid_semantic_error": hybrid_semantic_error,
                "hybrid_semantic_enabled": hybrid_semantic_enabled,
            }
            for method in METHODS:
                evidence = method_rows[method].get(document_id, {})
                row[f"{method}_rank"] = evidence.get("rank")
                row[f"{method}_score"] = evidence.get("score")
                if method == "hybrid":
                    for signal in (
                        "lexical_score", "original_query_score", "synonym_query_score",
                        "semantic_score", "retrieval_method", "relevance_explanation",
                    ):
                        row[f"hybrid_{signal}"] = evidence.get(signal)
            pool_rows.append(row)

        query_run_rows.append({
            "query_id": query_id,
            "query": query,
            "query_category": str(query_row.category),
            "query_type": str(query_row.query_type),
            "keyword_candidates": len(method_rows["keyword"]),
            "tfidf_candidates": len(method_rows["tfidf"]),
            "semantic_candidates": len(method_rows["semantic"]),
            "hybrid_candidates": len(method_rows["hybrid"]),
            "unique_pool_size": len(pooled_ids),
            "keyword_latency_ms": keyword_seconds * 1000,
            "tfidf_latency_ms": tfidf_seconds * 1000,
            "semantic_error": semantic_error,
            "hybrid_semantic_error": hybrid_semantic_error,
        })

    pool = pd.DataFrame(pool_rows, columns=POOL_COLUMNS)
    annotations = pool[list(("query_id", "query", "document_id", "document_text", "category"))].copy()
    annotations["relevance_grade"] = ""
    annotations["reviewer_notes"] = ""
    annotations = annotations.loc[:, ANNOTATION_COLUMNS]
    return pool, annotations, pd.DataFrame(query_run_rows)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-file", type=Path, default=DEFAULT_QUERY_PATH)
    parser.add_argument("--dataset", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    annotation_path = output_dir / "human_relevance_annotations.csv"
    candidate_path = output_dir / "candidate_pool.csv"
    if annotation_path.exists() or candidate_path.exists():
        parser.error(
            f"refusing to overwrite existing benchmark artifacts in {output_dir}; "
            "choose a new --output-dir to preserve candidate history and human judgments"
        )

    documents = pd.read_csv(args.dataset).fillna("")
    queries = pd.read_csv(args.query_file).fillna("")
    semantic = OllamaSemanticSearch()
    pool, annotations, query_runs = build_candidate_pool(
        documents, queries, semantic_engine=semantic, top_k=args.top_k, seed=args.seed,
    )
    pool.to_csv(candidate_path, index=False)
    annotations.to_csv(annotation_path, index=False)
    query_runs.to_csv(output_dir / "query_run_metadata.csv", index=False)
    (output_dir / "run_metadata.json").write_text(json.dumps({
        "dataset_path": str(args.dataset.resolve()),
        "dataset_sha256": _sha256(args.dataset),
        "document_count": len(documents),
        "query_file": str(args.query_file.resolve()),
        "query_count": len(queries),
        "top_k": args.top_k,
        "random_seed": args.seed,
        "semantic_model": semantic.model,
        "semantic_cache_dir": str(semantic.cache_dir),
        "ranking_minimum_relevance": 0.0,
        "notes": "No labels assigned; annotation grades are intentionally blank.",
    }, indent=2), encoding="utf-8")

    print(f"Queries: {len(queries)}; documents: {len(documents)}")
    print(f"Pooled query-document candidates: {len(pool)}")
    print(f"Blank annotation rows: {len(annotations)}")
    print(f"Semantic failures: {int(query_runs['semantic_error'].astype(bool).sum())}")
    print(f"Candidate pool: {candidate_path}")
    print(f"Annotation template: {annotation_path}")
    print("All relevance_grade cells are blank; human review is required.")


if __name__ == "__main__":
    main()
