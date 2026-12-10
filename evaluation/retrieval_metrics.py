
import pandas as pd
from pathlib import Path

from search_engine.inverted_index import InvertedIndex
from search_engine.keyword_search import KeywordSearch
from search_engine.tfidf_search import TFIDFSearch
from agents.ranking_agent import RankingAgent

from evaluation.relevance_judgments import RELEVANCE_JUDGMENTS, COMPLETE_JUDGMENT_QUERIES
from evaluation.judgment_validation import require_valid_relevance_judgments


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "ag_news_10000.csv"
OUTPUT_PATH = ROOT / "evaluation" / "retrieval_quality.csv"


def precision_at_k(retrieved, relevant, k=5):
    retrieved_top_k = list(dict.fromkeys(retrieved))[:k]

    relevant_retrieved = len(
        set(retrieved_top_k) & set(relevant)
    )

    return relevant_retrieved / k


def recall_at_k(retrieved, relevant, k=5):
    if not relevant:
        return 0.0

    retrieved_top_k = list(dict.fromkeys(retrieved))[:k]

    relevant_retrieved = len(
        set(retrieved_top_k) & set(relevant)
    )

    return relevant_retrieved / len(relevant)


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
    hybrid_ranker = RankingAgent(tfidf_engine)

    evaluation_results = []

    for query, relevant_docs in complete_judgments.items():

        keyword_results, _ = keyword_engine.search(
            query, mode="OR"
        )
        tfidf_results, _ = tfidf_engine.search(query, top_k=5)
        tfidf_ids = [row["document_id"] for row in tfidf_results]
        hybrid = hybrid_ranker.rank(
            query,
            keyword_results,
            minimum_relevance=0.12,
            semantic_enabled=True,
        )
        hybrid_ids = [row["document_id"] for row in hybrid["ranked_documents"]]

        evaluation_results.append({
            "Query": query,
            "Keyword Precision@5": precision_at_k(keyword_results, relevant_docs),
            "Keyword Recall@5": recall_at_k(keyword_results, relevant_docs),
            "TF-IDF Precision@5": precision_at_k(tfidf_ids, relevant_docs),
            "TF-IDF Recall@5": recall_at_k(tfidf_ids, relevant_docs),
            "Hybrid Precision@5": precision_at_k(hybrid_ids, relevant_docs),
            "Hybrid Recall@5": recall_at_k(hybrid_ids, relevant_docs),
            "Keyword Results": len(keyword_results),
            "TF-IDF Results": len(tfidf_results),
            "Hybrid Results": len(hybrid_ids),
            "Keyword Top 5 IDs": ", ".join(keyword_results[:5]),
            "TF-IDF Top 5 IDs": ", ".join(tfidf_ids[:5]),
            "Hybrid Top 5 IDs": ", ".join(hybrid_ids[:5]),
        })

    results_df = pd.DataFrame(evaluation_results)

    print("\nKEYWORD / TF-IDF / HYBRID RETRIEVAL QUALITY (existing relevance judgments)")
    print(results_df.to_string(index=False))

    print("\nAVERAGE METRICS")

    metric_columns = [
        "Keyword Precision@5", "Keyword Recall@5",
        "TF-IDF Precision@5", "TF-IDF Recall@5",
        "Hybrid Precision@5", "Hybrid Recall@5",
    ]

    for column in metric_columns:
        print(f"{column}: {results_df[column].mean():.4f}")

    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nSaved to evaluation/retrieval_quality.csv")


if __name__ == "__main__":
    main()
