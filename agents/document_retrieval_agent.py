from search_engine.keyword_search import KeywordSearch


class DocumentRetrievalAgent:
    def __init__(self, documents, inverted_index):
        self.documents = documents
        self.engine = KeywordSearch(inverted_index)

    def retrieve(self, original_query, limit=50):
        # Keep the first candidate set anchored to the user's own words.
        ids, elapsed = self.engine.search(original_query, mode="OR")
        candidate_ids = ids[:limit]
        selected = self.documents[self.documents["document_id"].astype(str).isin(set(map(str, candidate_ids)))]
        records = selected[["document_id", "category", "text"]].to_dict("records")
        return {
            "documents": records,
            "keyword_candidate_ids": [str(doc_id) for doc_id in candidate_ids],
            "retrieval_time": elapsed,
        }
