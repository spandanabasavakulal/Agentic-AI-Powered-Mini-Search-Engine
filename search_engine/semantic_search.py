"""Optional local semantic scoring using Ollama's embedding endpoint."""
import os

import numpy as np
import requests
from sklearn.metrics.pairwise import cosine_similarity

from agents.diagnostics import safe_error_message


class OllamaSemanticSearch:
    def __init__(self, model="nomic-embed-text:latest", base_url="http://localhost:11434", timeout=120):
        self.model = model
        self.embed_url = f"{base_url.rstrip('/')}/api/embed"
        self.timeout = timeout
        self.document_vectors = None
        self.document_ids = None
        self.query_vectors = {}
        self.error = None

    @staticmethod
    def enabled_by_default():
        return os.getenv("SEMANTIC_RETRIEVAL_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}

    def _embed(self, inputs):
        response = requests.post(
            self.embed_url,
            json={"model": self.model, "input": inputs},
            timeout=self.timeout,
        )
        response.raise_for_status()
        vectors = response.json().get("embeddings")
        if not vectors or len(vectors) != len(inputs):
            raise ValueError("Ollama returned an invalid embedding response")
        return np.asarray(vectors, dtype=np.float32)

    def score_documents(self, query, documents):
        """Return real cosine similarities, or None when local embeddings fail."""
        try:
            ids = tuple(documents["document_id"].astype(str))
            if self.document_vectors is None or self.document_ids != ids:
                texts = ["search_document: " + str(text) for text in documents["text"]]
                self.document_vectors = self._embed(texts)
                self.document_ids = ids
            if query not in self.query_vectors:
                self.query_vectors[query] = self._embed(["search_query: " + query])[0]
            scores = cosine_similarity(self.query_vectors[query].reshape(1, -1), self.document_vectors).ravel()
            return {doc_id: float(score) for doc_id, score in zip(ids, scores)}
        except (requests.RequestException, ValueError, KeyError) as error:
            self.error = safe_error_message(error)
            return None
