
import pandas as pd
from statistics import mean
from pathlib import Path

from search_engine.inverted_index import InvertedIndex
from search_engine.keyword_search import KeywordSearch
from search_engine.tfidf_search import TFIDFSearch


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "ag_news_10000.csv"
OUTPUT_PATH = ROOT / "evaluation" / "search_comparison.csv"


def main():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Build Keyword Search
    inverted_index = InvertedIndex()
    inverted_index.build_index(df)

    keyword_engine = KeywordSearch(inverted_index)

    # Build TF-IDF Search
    tfidf_engine = TFIDFSearch()
    tfidf_engine.build_index(df)

    # Test queries
    queries = [
        "technology business",
        "football world cup",
        "stock market economy",
        "artificial intelligence",
        "government international news"
    ]

    comparison_results = []

    for query in queries:

        print("\n" + "=" * 60)
        print("QUERY:", query)
        print("=" * 60)

        # Keyword Search
        keyword_results, keyword_time = keyword_engine.search(
            query, mode="OR"
        )

        # TF-IDF Search
        tfidf_results, tfidf_time = tfidf_engine.search(
            query, top_k=10
        )

        print("\nKEYWORD SEARCH")
        print("Total Results:", len(keyword_results))
        print("Top 10:", keyword_results[:10])
        print("Execution Time:", round(keyword_time * 1000, 4), "ms")

        print("\nTF-IDF SEARCH")
        print("Total Results:", len(tfidf_results))
        print("Top 10:", [r["document_id"] for r in tfidf_results])
        print("Execution Time:", round(tfidf_time * 1000, 4), "ms")

        comparison_results.append({
            "Query": query,
            "Keyword Results": len(keyword_results),
            "TF-IDF Results": len(tfidf_results),
            "Keyword Time (ms)": keyword_time * 1000,
            "TF-IDF Time (ms)": tfidf_time * 1000
        })

    # Create comparison table
    results_df = pd.DataFrame(comparison_results)

    print("\n\nFINAL COMPARISON TABLE")
    print(results_df.to_string(index=False))

    print("\nAVERAGE EXECUTION TIME")
    print(
        "Keyword Search:",
        round(mean(results_df["Keyword Time (ms)"]), 4),
        "ms"
    )

    print(
        "TF-IDF Search:",
        round(mean(results_df["TF-IDF Time (ms)"]), 4),
        "ms"
    )

    # Save results
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nComparison saved to evaluation/search_comparison.csv")


if __name__ == "__main__":
    main()
