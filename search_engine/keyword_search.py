
import time

from search_engine.inverted_index import InvertedIndex
from search_engine.preprocessing import preprocess_text


class KeywordSearch:

    def __init__(self, inverted_index):
        self.index = inverted_index

    def search(self, query, mode="OR"):

        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not isinstance(mode, str) or mode.upper() not in {"OR", "AND"}:
            raise ValueError("Mode must be OR or AND")

        start_time = time.perf_counter()

        # Process query
        query_tokens = list(set(preprocess_text(query)))

        if not query_tokens:
            return [], 0.0

        # Retrieve matching documents
        document_scores = {}

        for token in query_tokens:

            doc_ids = self.index.index.get(token, set())

            for doc_id in doc_ids:
                document_scores[doc_id] = (
                    document_scores.get(doc_id, 0) + 1
                )

        # Apply search logic
        if mode.upper() == "AND":

            results = [
                doc_id
                for doc_id, score in document_scores.items()
                if score == len(query_tokens)
            ]

        elif mode.upper() == "OR":

            results = list(document_scores.keys())

        # Rank by matching query terms
        results.sort(
            key=lambda doc_id: (
                -document_scores[doc_id],
                doc_id
            )
        )

        execution_time = time.perf_counter() - start_time

        return results, execution_time


if __name__ == "__main__":

    import pandas as pd

    # Load dataset
    df = pd.read_csv("data/raw/ag_news_10000.csv")

    # Build inverted index
    inverted_index = InvertedIndex()
    inverted_index.build_index(df)

    # Initialize keyword search
    engine = KeywordSearch(inverted_index)

    query = "technology business"

    # OR Search
    or_results, or_time = engine.search(query, mode="OR")

    print("\nOR SEARCH RESULTS")
    print("Query:", query)
    print("Total documents:", len(or_results))
    print("Top 10:", or_results[:10])
    print("Execution time:", round(or_time * 1000, 4), "ms")

    # AND Search
    and_results, and_time = engine.search(query, mode="AND")

    print("\nAND SEARCH RESULTS")
    print("Query:", query)
    print("Total documents:", len(and_results))
    print("Top 10:", and_results[:10])
    print("Execution time:", round(and_time * 1000, 4), "ms")
