import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from agents.ranking_agent import RankingAgent
from evaluation.retrieval_metrics import f1_at_k, ndcg_at_k, precision_at_k, recall_at_k
from search_engine.inverted_index import InvertedIndex
from search_engine.keyword_search import KeywordSearch
from search_engine.tfidf_search import TFIDFSearch
from search_engine.semantic_search import OllamaSemanticSearch


class FakeSemanticSearch:
    def __init__(self, scores=None, error=None):
        self.scores = scores or {}
        self.error = error

    def score_documents(self, query, documents):
        return self.scores


class SearchEngineTests(unittest.TestCase):
    def setUp(self):
        self.documents = pd.DataFrame([
            {"document_id": "DOC_00001", "category": "Sports", "text": "Football club wins the final."},
            {"document_id": "DOC_00002", "category": "Sports", "text": "Football team prepares for the final."},
            {"document_id": "DOC_00003", "category": "World", "text": "Parliament debates a new law."},
        ])
        self.index = InvertedIndex()
        self.index.build_index(self.documents)

    def test_keyword_empty_or_and_and_invalid_mode(self):
        search = KeywordSearch(self.index)
        self.assertEqual(search.search("   ")[0], [])
        self.assertEqual(search.search("football final", mode="AND")[0], ["DOC_00001", "DOC_00002"])
        self.assertEqual(search.search("football law", mode="OR")[0], ["DOC_00001", "DOC_00002", "DOC_00003"])
        with self.assertRaises(ValueError):
            search.search("football", mode="XOR")
        with self.assertRaises(TypeError):
            search.search(None)

    def test_tfidf_and_hybrid_have_unique_dataset_ids(self):
        tfidf = TFIDFSearch()
        tfidf.build_index(self.documents)
        self.assertEqual(tfidf.search("football", top_k=2)[0][0]["document_id"], "DOC_00002")
        ranker = RankingAgent(tfidf, FakeSemanticSearch({
            "DOC_00001": 0.8, "DOC_00002": 0.75, "DOC_00003": 0.1,
        }))
        result = ranker.rank("football", ["DOC_00001", "DOC_00002"], top_k=5, minimum_relevance=0.0)
        ids = [row["document_id"] for row in result["ranked_documents"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(set(ids).issubset(set(self.documents.document_id)))

    def test_ranking_reports_semantic_failure_and_returns_lexical_results(self):
        class OfflineSemanticSearch:
            error = "Ollama unavailable"

            def score_documents(self, query, documents):
                return None

        tfidf = TFIDFSearch()
        tfidf.build_index(self.documents)
        agent = RankingAgent(tfidf, OfflineSemanticSearch())
        result = agent.rank("football", ["DOC_00001", "DOC_00002"], semantic_enabled=True)
        self.assertFalse(result["semantic_enabled"])
        self.assertEqual(result["semantic_error"], "Ollama unavailable")
        self.assertTrue(result["ranked_documents"])

    def test_metrics_and_invalid_k(self):
        retrieved, relevant = ["a", "b", "c"], ["a", "c"]
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 3), 2 / 3)
        self.assertEqual(recall_at_k(retrieved, relevant, 3), 1.0)
        self.assertAlmostEqual(f1_at_k(retrieved, relevant, 3), 0.8)
        self.assertAlmostEqual(ndcg_at_k(retrieved, relevant, 3), 0.9197207891)
        for metric in (precision_at_k, recall_at_k, f1_at_k, ndcg_at_k):
            with self.subTest(metric=metric.__name__), self.assertRaises(ValueError):
                metric([], [], 0)

    def test_invalid_top_k_and_blank_hybrid_query_are_handled(self):
        tfidf = TFIDFSearch()
        tfidf.build_index(self.documents)
        for value in (0, -1, 1.5, True):
            with self.subTest(top_k=value), self.assertRaises(ValueError):
                tfidf.search("football", top_k=value)
        ranker = RankingAgent(tfidf, FakeSemanticSearch())
        self.assertEqual(ranker.rank("   ")["ranked_documents"], [])
        with self.assertRaises(ValueError):
            ranker.rank("football", minimum_relevance=1.1)

    def test_duplicate_ids_do_not_duplicate_ranked_results(self):
        duplicate_docs = pd.concat([self.documents.iloc[[0]], self.documents.iloc[[0]]], ignore_index=True)
        tfidf = TFIDFSearch()
        tfidf.build_index(duplicate_docs)
        ranker = RankingAgent(tfidf, FakeSemanticSearch({"DOC_00001": 0.8}))
        rows = ranker.rank("football", ["DOC_00001", "DOC_00001"], minimum_relevance=0.0)["ranked_documents"]
        self.assertEqual([row["document_id"] for row in rows], ["DOC_00001"])

    def test_semantic_partial_batch_checkpoint_resumes(self):
        sample = pd.DataFrame({"document_id": ["T1", "T2", "T3"], "text": ["one", "two", "three"]})
        with tempfile.TemporaryDirectory() as cache_dir:
            first = OllamaSemanticSearch(batch_size=2, cache_dir=cache_dir)
            calls = [0]

            def fail_after_first_batch(batch):
                calls[0] += 1
                if calls[0] == 2:
                    raise requests.ConnectionError("simulated interruption")
                return np.ones((len(batch), 3), dtype=np.float32)

            first._embed_batch = fail_after_first_batch
            self.assertIsNone(first.score_documents("query", sample))
            checkpoint = next(Path(cache_dir).glob("*.partial.npz"))
            with np.load(checkpoint, allow_pickle=False) as saved:
                self.assertEqual(int(saved["completed"]), 2)
                self.assertEqual(saved["vectors"].shape, (2, 3))

            resumed = OllamaSemanticSearch(batch_size=2, cache_dir=cache_dir)
            resume_calls = [0]

            def finish_remaining(batch):
                resume_calls[0] += 1
                return np.full((len(batch), 3), 2, dtype=np.float32)

            resumed._embed_batch = finish_remaining
            scores = resumed.score_documents("query", sample)
            self.assertEqual(resumed.document_vectors.shape, (3, 3))
            self.assertEqual(len(scores), 3)
            self.assertEqual(resume_calls[0], 2)
            self.assertEqual(list(Path(cache_dir).glob("*.partial.npz")), [])

    def test_semantic_cache_hit_reuses_document_vectors(self):
        sample = pd.DataFrame({"document_id": ["T1", "T2"], "text": ["one", "two"]})
        with tempfile.TemporaryDirectory() as cache_dir:
            first = OllamaSemanticSearch(batch_size=2, cache_dir=cache_dir)
            first._embed_batch = lambda batch: np.ones((len(batch), 3), dtype=np.float32)
            first.score_documents("first query", sample)

            second = OllamaSemanticSearch(batch_size=2, cache_dir=cache_dir)
            calls = []
            second._embed_batch = lambda batch: (calls.append(len(batch)) or np.ones((len(batch), 3), dtype=np.float32))
            scores = second.score_documents("different query", sample)
            self.assertEqual(len(scores), 2)
            self.assertEqual(second.document_vectors.shape, (2, 3))
            self.assertEqual(calls, [1])  # only the new query is embedded

    def test_semantic_cache_rejects_nonfinite_vectors(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            path = Path(cache_dir) / "bad.npz"
            np.savez(
                path,
                fingerprint=np.asarray("fingerprint"),
                document_ids=np.asarray(["T1"], dtype=str),
                vectors=np.asarray([[np.nan, 0.0]], dtype=np.float32),
            )
            loaded = OllamaSemanticSearch._load_cached_vectors(path, "fingerprint", ("T1",))
            self.assertIsNone(loaded)


if __name__ == "__main__":
    unittest.main()
