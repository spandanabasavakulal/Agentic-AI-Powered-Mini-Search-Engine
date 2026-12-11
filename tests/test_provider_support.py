import os
import sys
import tempfile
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
