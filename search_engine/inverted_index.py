
import pandas as pd
from collections import defaultdict

from search_engine.preprocessing import preprocess_text


class InvertedIndex:

    def __init__(self):
        self.index = defaultdict(set)

    def build_index(self, documents):

        for _, row in documents.iterrows():

            doc_id = row["document_id"]
            text = row["text"]

            tokens = preprocess_text(text)

            for token in set(tokens):
                self.index[token].add(doc_id)

        print("Inverted Index built successfully!")

    def search(self, query):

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
    df = pd.read_csv("data/raw/ag_news_200.csv")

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
