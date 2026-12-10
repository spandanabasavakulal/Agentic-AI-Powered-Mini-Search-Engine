
import pandas as pd
from pathlib import Path

from search_engine.inverted_index import InvertedIndex
from search_engine.keyword_search import KeywordSearch
from search_engine.tfidf_search import TFIDFSearch
from agents.ranking_agent import RankingAgent
from search_engine.semantic_search import OllamaSemanticSearch

from evaluation.relevance_judgments import RELEVANCE_JUDGMENTS, COMPLETE_JUDGMENT_QUERIES
from evaluation.judgment_validation import require_valid_relevance_judgments


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "ag_news_10000.csv"
OUTPUT_PATH = ROOT / "evaluation" / "retrieval_quality.csv"


def precision_at_k(retrieved, relevant, k=5):
    if k <= 0:
        raise ValueError("k must be a positive integer")
    retrieved_top_k = list(dict.fromkeys(retrieved))[:k]
    return len(set(retrieved_top_k) & set(relevant)) / k


def recall_at_k(retrieved, relevant, k=5):
    if k <= 0:
        raise ValueError("k must be a positive integer")
    if not relevant:
        return 0.0
    retrieved_top_k = list(dict.fromkeys(retrieved))[:k]
    return len(set(retrieved_top_k) & set(relevant)) / len(set(relevant))


def f1_at_k(retrieved, relevant, k=5):
    precision = precision_at_k(retrieved, relevant, k)
    recall = recall_at_k(retrieved, relevant, k)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def ndcg_at_k(retrieved, relevant, k=5):
    """Binary-relevance normalized discounted cumulative gain at k."""
    import math

    if k <= 0:
        raise ValueError("k must be a positive integer")
    relevant_ids = set(relevant)
    if not relevant_ids:
        return 0.0
    retrieved_top_k = list(dict.fromkeys(retrieved))[:k]
    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, document_id in enumerate(retrieved_top_k)
        if document_id in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / ideal_dcg if ideal_dcg else 0.0


def _metric_set(retrieved, relevant, k=5):
    return {
        "Precision@5": precision_at_k(retrieved, relevant, k),
        "Recall@5": recall_at_k(retrieved, relevant, k),
        "F1@5": f1_at_k(retrieved, relevant, k),
        "nDCG@5": ndcg_at_k(retrieved, relevant, k),
    }


def main():

    df = pd.read_csv(DATA_PATH)
    require_valid_relevance_judgments(RELEVANCE_JUDGMENTS, df["document_id"])
    complete_judgments = {
        query: ids for query, ids in RELEVANCE_JUDGMENTS.items()
        if query in COMPLETE_JUDGMENT_QUERIES
    }
    if not complete_judgments:
        raise ValueError("No complete, content-verified judgment sets are available for evaluation")

    inverted_index = InvertedIndex()
    inverted_index.build_index(df)

    keyword_engine = KeywordSearch(inverted_index)

    tfidf_engine = TFIDFSearch()
    tfidf_engine.build_index(df)
    semantic_engine = OllamaSemanticSearch()
    hybrid_ranker = RankingAgent(tfidf_engine, semantic_engine)

    evaluation_results = []

    for query, relevant_docs in complete_judgments.items():

        keyword_results, _ = keyword_engine.search(
            query, mode="OR"
        )
        tfidf_results, _ = tfidf_engine.search(query, top_k=5)
        tfidf_ids = [row["document_id"] for row in tfidf_results]
        semantic_scores = semantic_engine.score_documents(query, df)
        semantic_ids = (
            [document_id for document_id, _ in sorted(
                semantic_scores.items(), key=lambda pair: (-pair[1], pair[0])
            )[:5]]
            if semantic_scores is not None else []
        )
        hybrid = hybrid_ranker.rank(
            query,
            keyword_results,
            top_k=5,
            minimum_relevance=0.12,
            semantic_enabled=True,
        )
        hybrid_ids = [row["document_id"] for row in hybrid["ranked_documents"]]
        row = {"Query": query}
        retrieval_sets = {
            "Keyword": keyword_results[:5],
            "TF-IDF": tfidf_ids,
            "Semantic": semantic_ids,
            "Hybrid": hybrid_ids,
        }
        for method, retrieved_ids in retrieval_sets.items():
            scores = (
                None if method == "Semantic" and semantic_scores is None
                else None if method == "Hybrid" and hybrid.get("semantic_error")
                else _metric_set(retrieved_ids, relevant_docs)
            )
            for metric in ("Precision@5", "Recall@5", "F1@5", "nDCG@5"):
                row[f"{method} {metric}"] = scores[metric] if scores else float("nan")
            row[f"{method} Top 5 IDs"] = ", ".join(retrieved_ids)
        row.update({
            "Keyword Results": len(keyword_results),
            "TF-IDF Results": len(tfidf_results),
            "Semantic Results": len(semantic_ids),
            "Hybrid Results": len(hybrid_ids),
            "Semantic Error": semantic_engine.error or "",
            "Hybrid Semantic Error": hybrid.get("semantic_error") or "",
        })
        evaluation_results.append(row)

    results_df = pd.DataFrame(evaluation_results)

    print("\nKEYWORD / TF-IDF / HYBRID RETRIEVAL QUALITY (existing relevance judgments)")
    print(results_df.to_string(index=False))

    print("\nAVERAGE METRICS")

    metric_columns = [column for column in results_df.columns if column.endswith(("Precision@5", "Recall@5", "F1@5", "nDCG@5"))]

    for column in metric_columns:
        print(f"{column}: {results_df[column].mean():.4f}")

    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nSaved to evaluation/retrieval_quality.csv")


if __name__ == "__main__":
    main()
