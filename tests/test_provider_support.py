import os
import sys
import tempfile
import threading
import time
import types as pytypes
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from agents.ollama_client import OllamaClient, _parse_model_json
from agents.answer_generation_agent import AnswerGenerationAgent
from agents.content_analysis_agent import ContentAnalysisAgent
from agents.query_understanding_agent import QueryUnderstandingAgent
from agents.ranking_agent import RankingAgent
from search_engine.semantic_search import OllamaSemanticSearch


class ProviderSupportTests(unittest.TestCase):
    def test_provider_selection_defaults_to_ollama_and_accepts_gemini(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(OllamaClient().provider, "ollama")
        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "test-key"}):
            client = OllamaClient()
            self.assertEqual(client.provider, "gemini")
            self.assertIsNone(client.chat_url)

    def test_unknown_provider_is_rejected(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "other"}):
            with self.assertRaisesRegex(ValueError, "LLM_PROVIDER"):
                OllamaClient()

    def test_all_llm_agent_dependencies_follow_selected_provider(self):
        class FakeTfidf:
            documents = pd.DataFrame({"document_id": [], "text": [], "category": []})

        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "test"}):
            query = QueryUnderstandingAgent()
            analysis = ContentAnalysisAgent()
            answer = AnswerGenerationAgent()
            ranking = RankingAgent(FakeTfidf())
        self.assertEqual([query.client.provider, analysis.client.provider, answer.client.provider], ["gemini"] * 3)
        self.assertEqual(ranking.semantic_search.provider, "gemini")

    def test_gemini_missing_api_key_fails_clearly_at_request_time(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}, clear=True):
            client = OllamaClient()
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                client.generate("hello")

    def test_json_parser_preserves_existing_backslash_repair(self):
        parsed = _parse_model_json(r'{"text":"stocks\a sharply"}')
        self.assertEqual(parsed["text"], "stocks\\a sharply")

    def test_gemini_generation_uses_structured_json_and_parses_it(self):
        calls = []

        class GenerateConfig:
            def __init__(self, **kwargs):
                self.values = kwargs

        class FakeClient:
            def __init__(self, **kwargs):
                self.models = self

            def generate_content(self, **kwargs):
                calls.append(kwargs)
                return pytypes.SimpleNamespace(text='{"ok": true}')

        fake_genai = pytypes.ModuleType("google.genai")
        fake_genai.Client = FakeClient
        fake_genai.types = pytypes.SimpleNamespace(GenerateContentConfig=GenerateConfig)
        fake_google = pytypes.ModuleType("google")
        fake_google.genai = fake_genai
        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "test"}), patch.dict(
            sys.modules, {"google": fake_google, "google.genai": fake_genai}
        ):
            result = OllamaClient().generate("prompt", json_mode=True, json_schema={"type": "object"}, max_tokens=100)
        self.assertEqual(result, {"ok": True})
        self.assertEqual(calls[0]["config"].values["response_json_schema"], {"type": "object"})

    def test_gemini_api_errors_propagate_without_fabricated_text(self):
        class GenerateConfig:
            def __init__(self, **kwargs):
                self.values = kwargs

        class FakeClient:
            def __init__(self, **kwargs):
                self.models = self

            def generate_content(self, **kwargs):
                raise RuntimeError("API rate limit exceeded")

        fake_genai = pytypes.ModuleType("google.genai")
        fake_genai.Client = FakeClient
        fake_genai.types = pytypes.SimpleNamespace(GenerateContentConfig=GenerateConfig)
        fake_google = pytypes.ModuleType("google")
        fake_google.genai = fake_genai
        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": "test"}), patch.dict(
            sys.modules, {"google": fake_google, "google.genai": fake_genai}
        ):
            with self.assertRaisesRegex(RuntimeError, "rate limit"):
                OllamaClient().generate("prompt")

    def test_gemini_embedding_dimensions_and_cache_fingerprint_are_provider_specific(self):
        sample = pd.DataFrame({"document_id": ["T1"], "text": ["article"]})
        instance = OllamaSemanticSearch(provider="gemini", cache_dir=tempfile.mkdtemp())
        instance._embed_batch = lambda batch: np.ones((len(batch), 768), dtype=np.float32)
        scores = instance.score_documents("question", sample)
        self.assertEqual(len(scores), 1)
        self.assertEqual(instance.document_vectors.shape, (1, 768))
        self.assertTrue(any(instance.cache_dir.glob("embeddings-*.npz")))

    def test_gemini_document_cache_reuses_vectors_across_instances(self):
        sample = pd.DataFrame({"document_id": ["T1", "T2"], "text": ["one article", "another article"]})
        with tempfile.TemporaryDirectory() as cache_dir:
            first = OllamaSemanticSearch(provider="gemini", cache_dir=cache_dir)
            first._embed_batch = lambda batch: np.ones((len(batch), 768), dtype=np.float32)
            self.assertEqual(len(first.score_documents("first question", sample)), 2)

            second = OllamaSemanticSearch(provider="gemini", cache_dir=cache_dir)
            calls = []
            second._embed_batch = lambda batch: (calls.append(list(batch)) or np.ones((len(batch), 768), dtype=np.float32))
            self.assertEqual(len(second.score_documents("second question", sample)), 2)
            self.assertEqual(calls, [["second question"]])

    def test_concurrent_sessions_share_single_document_embedding_build(self):
        sample = pd.DataFrame({"document_id": ["T1", "T2"], "text": ["one article", "another article"]})
        instance = OllamaSemanticSearch(provider="gemini", cache_dir=tempfile.mkdtemp())
        calls = []

        def embed(batch):
            if len(batch) > 1:
                calls.append("document batch")
                time.sleep(0.02)
            return np.ones((len(batch), 3), dtype=np.float32)

        instance._embed_batch = embed
        results = []
        workers = [
            threading.Thread(target=lambda query=query: results.append(instance.score_documents(query, sample)))
            for query in ("query one", "query two")
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        self.assertEqual(len(results), 2)
        self.assertTrue(all(result and len(result) == 2 for result in results))
        self.assertEqual(calls, ["document batch"])

    def test_gemini_quota_exhaustion_opens_circuit_without_retries(self):
        class QuotaError(RuntimeError):
            code = 429
            status = "RESOURCE_EXHAUSTED"

        class EmbedConfig:
            def __init__(self, **kwargs):
                self.values = kwargs

        calls = []

        class FakeClient:
            def __init__(self, **kwargs):
                self.models = self

            def embed_content(self, **kwargs):
                calls.append(kwargs)
                raise QuotaError("Gemini API quota exceeded: RESOURCE_EXHAUSTED")

        fake_genai = pytypes.ModuleType("google.genai")
        fake_genai.Client = FakeClient
        fake_genai.types = pytypes.SimpleNamespace(EmbedContentConfig=EmbedConfig)
        fake_google = pytypes.ModuleType("google")
        fake_google.genai = fake_genai
        instance = OllamaSemanticSearch(provider="gemini", cache_dir=tempfile.mkdtemp())
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}), patch.dict(
            sys.modules, {"google": fake_google, "google.genai": fake_genai}
        ):
            with self.assertRaisesRegex(RuntimeError, "quota is exhausted"):
                instance._embed_batch(["article"])
            with self.assertRaisesRegex(RuntimeError, "paused"):
                instance._embed_batch(["another article"])
        self.assertEqual(len(calls), 1)
        self.assertTrue(instance._gemini_quota_exhausted)

    def test_gemini_transient_429_uses_bounded_exponential_backoff(self):
        class RateLimitError(RuntimeError):
            code = 429
            status = "TOO_MANY_REQUESTS"

        class EmbedConfig:
            def __init__(self, **kwargs):
                self.values = kwargs

        calls = []

        class FakeClient:
            def __init__(self, **kwargs):
                self.models = self

            def embed_content(self, **kwargs):
                calls.append(kwargs)
                if len(calls) < 3:
                    raise RateLimitError("temporary rate limit")
                return pytypes.SimpleNamespace(embeddings=[pytypes.SimpleNamespace(values=[1.0, 0.0])])

        fake_genai = pytypes.ModuleType("google.genai")
        fake_genai.Client = FakeClient
        fake_genai.types = pytypes.SimpleNamespace(EmbedContentConfig=EmbedConfig)
        fake_google = pytypes.ModuleType("google")
        fake_google.genai = fake_genai
        instance = OllamaSemanticSearch(provider="gemini", cache_dir=tempfile.mkdtemp())
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}), patch.dict(
            sys.modules, {"google": fake_google, "google.genai": fake_genai}
        ), patch("search_engine.semantic_search.time.sleep") as sleep:
            vectors = instance._embed_batch(["article"])
        self.assertEqual(vectors.shape, (1, 2))
        self.assertEqual(len(calls), 3)  # original call plus two bounded retries
        backoffs = [args.args[0] for args in sleep.call_args_list if args.args[0] in (1.0, 2.0)]
        self.assertEqual(backoffs, [1.0, 2.0])

    def test_quota_exhaustion_falls_back_to_lexical_ranking(self):
        from search_engine.tfidf_search import TFIDFSearch

        docs = pd.DataFrame([
            {"document_id": "DOC_00001", "category": "Sports", "text": "Football club wins the final."},
            {"document_id": "DOC_00002", "category": "Sports", "text": "Football team prepares for the final."},
        ])
        tfidf = TFIDFSearch()
        tfidf.build_index(docs)
        semantic = OllamaSemanticSearch(provider="gemini", cache_dir=tempfile.mkdtemp())
        semantic._gemini_quota_exhausted = True
        ranker = RankingAgent(tfidf, semantic)
        result = ranker.rank("football", ["DOC_00001", "DOC_00002"], minimum_relevance=0.0)
        self.assertFalse(result["semantic_enabled"])
        self.assertIn("quota is exhausted", result["semantic_error"])
        self.assertTrue(result["ranked_documents"])

    def test_gemini_embedding_sdk_receives_matching_retrieval_configuration(self):
        calls = []

        class EmbedConfig:
            def __init__(self, **kwargs):
                self.values = kwargs

        class FakeClient:
            def __init__(self, **kwargs):
                self.models = self

            def embed_content(self, **kwargs):
                calls.append(kwargs)
                return pytypes.SimpleNamespace(embeddings=[pytypes.SimpleNamespace(values=[0.0] * 768)])

        fake_genai = pytypes.ModuleType("google.genai")
        fake_genai.Client = FakeClient
        fake_genai.types = pytypes.SimpleNamespace(EmbedContentConfig=EmbedConfig)
        fake_google = pytypes.ModuleType("google")
        fake_google.genai = fake_genai
        instance = OllamaSemanticSearch(provider="gemini", cache_dir=tempfile.mkdtemp())
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}), patch.dict(
            sys.modules, {"google": fake_google, "google.genai": fake_genai}
        ):
            vectors = instance._embed_batch(["news article"])
        self.assertEqual(vectors.shape, (1, 768))
        self.assertEqual(calls[0]["config"].values, {"task_type": "RETRIEVAL_DOCUMENT", "output_dimensionality": 768})

    def test_gemini_embedding_dimension_mismatch_falls_back(self):
        sample = pd.DataFrame({"document_id": ["T1"], "text": ["article"]})
        instance = OllamaSemanticSearch(provider="gemini", cache_dir=tempfile.mkdtemp())
        instance._embed_batch = lambda batch: np.ones((len(batch), 3 if "article" in batch[0] else 4), dtype=np.float32)
        self.assertIsNone(instance.score_documents("question", sample))
        self.assertIn("different dimensions", instance.error)

    def test_embedding_api_failure_is_reported_as_semantic_fallback(self):
        sample = pd.DataFrame({"document_id": ["T1"], "text": ["article"]})
        instance = OllamaSemanticSearch(provider="gemini", cache_dir=tempfile.mkdtemp())
        instance._embed_batch = lambda batch: (_ for _ in ()).throw(RuntimeError("rate limited"))
        self.assertIsNone(instance.score_documents("question", sample))
        self.assertIn("rate limited", instance.error)

    def test_embedding_cache_paths_are_separated_by_model(self):
        sample = pd.DataFrame({"document_id": ["T1"], "text": ["article"]})
        with tempfile.TemporaryDirectory() as cache_dir:
            first = OllamaSemanticSearch(provider="ollama", model="model-one", cache_dir=cache_dir)
            with patch.dict(os.environ, {"GEMINI_EMBEDDING_MODEL": "model-one"}):
                second = OllamaSemanticSearch(provider="gemini", cache_dir=cache_dir)
            first._embed_batch = lambda batch: np.ones((len(batch), 3), dtype=np.float32)
            second._embed_batch = lambda batch: np.ones((len(batch), 3), dtype=np.float32)
            first.score_documents("question", sample)
            second.score_documents("question", sample)
            self.assertEqual(len(list(first.cache_dir.glob("embeddings-*.npz"))), 2)


if __name__ == "__main__":
    unittest.main()
