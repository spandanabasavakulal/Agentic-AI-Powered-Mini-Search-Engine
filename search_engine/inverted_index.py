
from collections import defaultdict

from search_engine.preprocessing import preprocess_text


class InvertedIndex:

    def __init__(self):
        self.index = defaultdict(set)

    def build_index(self, documents):
        required = {"document_id", "text"}
        if not required.issubset(documents.columns):
            raise ValueError("documents must include document_id and text columns")
        # Replace previous contents on rebuild; this also keeps repeated
        # Streamlit/resource initialization from accumulating stale IDs.
        self.index = defaultdict(set)
        for doc_id, text in documents[["document_id", "text"]].itertuples(index=False, name=None):
            tokens = preprocess_text(text)

            for token in set(tokens):
                self.index[token].add(doc_id)

        print("Inverted Index built successfully!")

    def search(self, query):

        if not isinstance(query, str):
            raise TypeError("query must be a string")

        query_tokens = preprocess_text(query)

        results = set()

        for token in query_tokens:
            results.update(self.index.get(token, set()))

        return sorted(results)

    def display_index(self, limit=10):

        print("\nSample Inverted Index:")

        for word, doc_ids in list(self.index.items())[:limit]:
            print(f"{word}: {sorted(doc_ids)}")


if __name__ == "__main__":

    # Load actual news dataset
    df = pd.read_csv("data/raw/ag_news_10000.csv")

    # Create index
    search_engine = InvertedIndex()

    # Build index
    search_engine.build_index(df)

    # Display sample index
    search_engine.display_index()

    # Test search
    query = "technology business"

    results = search_engine.search(query)

    print("\nSearch Query:", query)
    print("Retrieved Documents:", results)
    print("Total Documents Found:", len(results))
