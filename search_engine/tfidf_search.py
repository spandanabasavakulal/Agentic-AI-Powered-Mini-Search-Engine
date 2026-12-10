
import pandas as pd
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from search_engine.preprocessing import preprocess_text


class TFIDFSearch:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            tokenizer=preprocess_text,
            token_pattern=None
        )

        self.tfidf_matrix = None
        self.documents = None

    def build_index(self, documents):

        self.documents = documents.copy()

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.documents["text"]
        )

        print("TF-IDF index built successfully!")

    def search(self, query, top_k=10):

        start_time = time.perf_counter()

        if self.tfidf_matrix is None:
            raise ValueError("Build the TF-IDF index first.")

        query_vector = self.vectorizer.transform([query])

        similarities = cosine_similarity(
            query_vector,
            self.tfidf_matrix
        ).flatten()

        ranked_indices = similarities.argsort()[::-1]

        results = []

        for idx in ranked_indices:

            score = similarities[idx]

            # Exclude documents with no matching terms
            if score <= 0:
                continue

            results.append({
                "document_id": self.documents.iloc[idx]["document_id"],
                "category": self.documents.iloc[idx]["category"],
                "score": float(score)
            })

            if len(results) == top_k:
                break

        execution_time = time.perf_counter() - start_time

        return results, execution_time

    def score_all(self, query):
        """Return raw cosine similarities for all indexed documents and elapsed time."""
        start_time = time.perf_counter()
        if self.tfidf_matrix is None:
            raise ValueError("Build the TF-IDF index first.")
        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        scores = {
            str(row["document_id"]): float(similarities[idx])
            for idx, (_, row) in enumerate(self.documents.iterrows())
        }
        return scores, time.perf_counter() - start_time


if __name__ == "__main__":

    df = pd.read_csv("data/raw/ag_news_200.csv")

    engine = TFIDFSearch()

    engine.build_index(df)

    query = "technology business"

    results, execution_time = engine.search(query)

    print("\nTF-IDF SEARCH RESULTS")
    print("Query:", query)

    for i, result in enumerate(results, start=1):

        print(
            f"{i}. {result['document_id']} | "
            f"{result['category']} | "
            f"Score: {result['score']:.4f}"
        )

    print("\nTotal results:", len(results))

    print(
        "Execution time:",
        round(execution_time * 1000, 4),
        "ms"
    )
