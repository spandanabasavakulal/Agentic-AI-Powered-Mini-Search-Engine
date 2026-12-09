
import pandas as pd

from search_engine.inverted_index import InvertedIndex
from search_engine.keyword_search import KeywordSearch
from search_engine.tfidf_search import TFIDFSearch

from evaluation.relevance_judgments import RELEVANCE_JUDGMENTS


def precision_at_k(retrieved, relevant, k=5):

    retrieved_top_k = retrieved[:k]

    if not retrieved_top_k:
        return 0.0

    relevant_retrieved = len(
        set(retrieved_top_k) & set(relevant)
    )

    return relevant_retrieved / len(retrieved_top_k)


def recall_at_k(retrieved, relevant, k=5):

    if not relevant:
        return 0.0

    retrieved_top_k = retrieved[:k]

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

        keyword_precision = precision_at_k(
            keyword_results, relevant_docs, k=5
        )

        keyword_recall = recall_at_k(
            keyword_results, relevant_docs, k=5
        )

        tfidf_precision = precision_at_k(
            tfidf_ids, relevant_docs, k=5
        )

        tfidf_recall = recall_at_k(
            tfidf_ids, relevant_docs, k=5
        )

        evaluation_results.append({
            "Query": query,
            "Keyword Precision@5": keyword_precision,
            "Keyword Recall@5": keyword_recall,
            "TF-IDF Precision@5": tfidf_precision,
            "TF-IDF Recall@5": tfidf_recall
        })

    results_df = pd.DataFrame(evaluation_results)

    print("\nRETRIEVAL QUALITY EVALUATION")
    print(results_df.to_string(index=False))

    print("\nAVERAGE METRICS")

    print(
        "Keyword Precision@5:",
        round(results_df["Keyword Precision@5"].mean(), 4)
    )

    print(
        "Keyword Recall@5:",
        round(results_df["Keyword Recall@5"].mean(), 4)
    )

    print(
        "TF-IDF Precision@5:",
        round(results_df["TF-IDF Precision@5"].mean(), 4)
    )

    print(
        "TF-IDF Recall@5:",
        round(results_df["TF-IDF Recall@5"].mean(), 4)
    )

    results_df.to_csv(
        "evaluation/retrieval_quality.csv",
        index=False
    )

    print("\nSaved to evaluation/retrieval_quality.csv")


if __name__ == "__main__":
    main()
