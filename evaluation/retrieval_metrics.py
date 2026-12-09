
import pandas as pd

from search_engine.inverted_index import InvertedIndex
from search_engine.keyword_search import KeywordSearch
from search_engine.tfidf_search import TFIDFSearch

from evaluation.relevance_judgments import RELEVANCE_JUDGMENTS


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

    df = pd.read_csv("data/raw/ag_news_200.csv")

    inverted_index = InvertedIndex()
    inverted_index.build_index(df)

    keyword_engine = KeywordSearch(inverted_index)

    tfidf_engine = TFIDFSearch()
    tfidf_engine.build_index(df)

    evaluation_results = []

    for query, relevant_docs in RELEVANCE_JUDGMENTS.items():

        keyword_results, _ = keyword_engine.search(
            query, mode="OR"
        )

        tfidf_results, _ = tfidf_engine.search(
            query, top_k=5
        )

        tfidf_ids = [
            result["document_id"]
            for result in tfidf_results
        ]

        evaluation_results.append({
            "Query": query,
            "Keyword Precision@5": precision_at_k(
                keyword_results, relevant_docs
            ),
            "Keyword Recall@5": recall_at_k(
                keyword_results, relevant_docs
            ),
            "TF-IDF Precision@5": precision_at_k(
                tfidf_ids, relevant_docs
            ),
            "TF-IDF Recall@5": recall_at_k(
                tfidf_ids, relevant_docs
            )
        })

    results_df = pd.DataFrame(evaluation_results)

    print("\nRETRIEVAL QUALITY EVALUATION")
    print(results_df.to_string(index=False))

    print("\nAVERAGE METRICS")

    metric_columns = [
        "Keyword Precision@5",
        "Keyword Recall@5",
        "TF-IDF Precision@5",
        "TF-IDF Recall@5"
    ]

    for column in metric_columns:
        print(f"{column}: {results_df[column].mean():.4f}")

    results_df.to_csv(
        "evaluation/retrieval_quality.csv",
        index=False
    )

    print("\nSaved to evaluation/retrieval_quality.csv")


if __name__ == "__main__":
    main()
