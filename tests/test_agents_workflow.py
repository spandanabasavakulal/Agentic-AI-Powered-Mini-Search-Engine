import unittest
from unittest.mock import patch

import pandas as pd

from agents.answer_generation_agent import AnswerGenerationAgent
from agents.content_analysis_agent import ContentAnalysisAgent
from agents.diagnostics import evidence_classifications_from_analysis
from agents.document_retrieval_agent import DocumentRetrievalAgent
from agents.query_understanding_agent import QueryUnderstandingAgent
from agents.ranking_agent import RankingAgent
from agents.ollama_client import OllamaClient
from search_engine.inverted_index import InvertedIndex
from search_engine.tfidf_search import TFIDFSearch
from workflow.graph import build_workflow


class QueueClient:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error

    def generate(self, *args, **kwargs):
        if self.error:
            raise self.error
        return self.result


class FakeSemanticSearch:
    error = None

    def score_documents(self, query, documents):
        return {str(doc_id): 0.8 for doc_id in documents.document_id}


class AgentAndWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.article = "Local football club wins the final."
        self.document = {"document_id": "DOC_00001", "category": "Sports", "text": self.article}
        self.documents = pd.DataFrame([self.document])
        self.index = InvertedIndex()
        self.index.build_index(self.documents)

    def test_query_understanding_success_and_exception_fallback(self):
        success = QueryUnderstandingAgent(QueueClient({
            "intent": "find news", "topic": "football", "expanded_query": "football", "keywords": ["football"],
        })).understand_query("football")
        self.assertFalse(success["used_fallback"])
        self.assertIn("football", success["keywords"])

        failure = QueryUnderstandingAgent(QueueClient(error=TimeoutError("test timeout")))
        fallback = failure.understand_query("football")
        self.assertTrue(fallback["used_fallback"])
        self.assertIn("test timeout", fallback["fallback_error"])

        empty = QueryUnderstandingAgent(QueueClient(error=AssertionError("must not call model")))
        self.assertTrue(empty.understand_query(" ")["empty_query"])
        self.assertFalse(empty.last_error)

    def test_document_retrieval_returns_source_records(self):
        agent = DocumentRetrievalAgent(self.documents, self.index)
        result = agent.retrieve("football")
        self.assertEqual(result["keyword_candidate_ids"], ["DOC_00001"])
        self.assertEqual(result["documents"][0]["text"], self.article)

    def test_ranking_agent_scores_document(self):
        tfidf = TFIDFSearch()
        tfidf.build_index(self.documents)
        agent = RankingAgent(tfidf, FakeSemanticSearch())
        result = agent.rank("football", ["DOC_00001"], minimum_relevance=0.1, semantic_enabled=True)
        self.assertEqual(result["ranked_documents"][0]["document_id"], "DOC_00001")
        self.assertIsNone(result["semantic_error"])

    def test_content_analysis_removes_unverified_summary_and_keeps_verbatim_source(self):
        raw = (
            "[DOC_00001] - **DIRECT** - football result\n"
            "The team also won a continental championship yesterday [DOC_00001]."
        )
        agent = ContentAnalysisAgent(QueueClient(raw))
        analysis = agent.analyze("football", [{**self.document, "relevance_score": 0.8}])
        self.assertIn("[DOC_00001] - DIRECT", analysis)
        self.assertIn("SOURCE_TEXT: " + self.article, analysis)
        self.assertNotIn("continental championship", analysis)
        self.assertEqual(evidence_classifications_from_analysis(analysis), {"DOC_00001": "direct"})

    def test_content_analysis_failure_is_reported_as_fallback(self):
        agent = ContentAnalysisAgent(QueueClient(error=TimeoutError("analysis timeout")))
        result = agent.analyze("football", [{**self.document, "relevance_score": 0.8}])
        self.assertEqual(agent.last_status, "fallback")
        self.assertIn("analysis timeout", agent.last_error)
        self.assertIn("Ollama is unavailable", result)

    def test_answer_accepts_only_verbatim_supported_claims(self):
        answer = AnswerGenerationAgent(QueueClient({"claims": [{
            "text": self.article,
            "citations": ["DOC_00001"],
        }]}))
        output = answer.generate(
            "football", "[DOC_00001] - DIRECT - article covers football", [{**self.document, "relevance_score": 0.8}],
        )
        self.assertEqual(answer.last_status, "completed")
        self.assertIn("[DOC_00001]", output)

        unsupported = AnswerGenerationAgent(QueueClient({"claims": [{
            "text": "The club won the international championship.",
            "citations": ["DOC_00001"],
        }]}))
        fallback = unsupported.generate(
            "football", "[DOC_00001] - DIRECT - article covers football", [{**self.document, "relevance_score": 0.8}],
        )
        self.assertEqual(unsupported.last_status, "fallback")
        self.assertTrue(fallback.startswith("**Showing classified source excerpts"))
        self.assertIn("verbatim in its cited article", unsupported.last_diagnostics["discard_reasons"][0])

    def test_answer_includes_distinct_classified_articles_when_model_uses_only_one(self):
        second = {"document_id": "DOC_00002", "category": "Sports", "text": "The team trained with friendly matches before the tournament.", "relevance_score": 0.7}
        agent = AnswerGenerationAgent(QueueClient({"claims": [{"text": self.article, "citations": ["DOC_00001"]}]}))
        answer = agent.generate(
            "football tournament",
            "[DOC_00001] - DIRECT\n[DOC_00002] - PARTIAL",
            [{**self.document, "relevance_score": 0.8}, second],
        )
        self.assertIn("[DOC_00001]", answer)
        self.assertIn("[PARTIAL]", answer)
        self.assertIn("[DOC_00002]", answer)

    def test_answer_with_no_evidence_returns_clear_no_result(self):
        answer = AnswerGenerationAgent(QueueClient(error=AssertionError("must not call model")))
        self.assertEqual(answer.generate("football", "", []), "No sufficiently relevant articles found in the dataset.")
        self.assertEqual(answer.last_status, "skipped")

    def test_answer_generation_timeout_keeps_source_fallback(self):
        answer = AnswerGenerationAgent(QueueClient(error=TimeoutError("answer timeout")))
        result = answer.generate(
            "football", "[DOC_00001] - DIRECT", [{**self.document, "relevance_score": 0.8}],
        )
        self.assertEqual(answer.last_status, "fallback")
        self.assertIn("answer timeout", answer.last_error)
        self.assertIn("[DOC_00001]", result)

    def test_five_agent_graph_preserves_ids_and_state_transitions(self):
        query_agent = QueryUnderstandingAgent(QueueClient({
            "intent": "find news", "topic": "football", "expanded_query": "football", "keywords": ["football"],
        }))
        retrieval_agent = DocumentRetrievalAgent(self.documents, self.index)
        tfidf = TFIDFSearch()
        tfidf.build_index(self.documents)
        ranker = RankingAgent(tfidf, FakeSemanticSearch())
        analyst = ContentAnalysisAgent(QueueClient("[DOC_00001] - DIRECT - match report"))
        answer = AnswerGenerationAgent(QueueClient({"claims": [{"text": self.article, "citations": ["DOC_00001"]}]}))
        graph = build_workflow(query_agent, retrieval_agent, ranker, analyst, answer)
        result = graph.invoke({"query": "football", "minimum_relevance": 0.1, "semantic_enabled": True})
        self.assertEqual(result["retrieved_ids"], ["DOC_00001"])
        self.assertEqual(result["errors"], [])
        self.assertEqual(answer.last_status, "completed")
        self.assertEqual(len(result["agent_telemetry"]), 5)
        self.assertIn("query_context", result)
        self.assertIn("context_exclusions", result)
        self.assertIn("[DOC_00001]", result["answer"])

    def test_ollama_client_sends_json_schema_and_parses_response(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"message": {"content": '{"claims": []}'}}

        schema = {"type": "object", "required": ["claims"]}
        with patch("agents.ollama_client.requests.post", return_value=Response()) as post:
            result = OllamaClient().generate("prompt", json_mode=True, json_schema=schema)
        self.assertEqual(result, {"claims": []})
        self.assertEqual(post.call_args.kwargs["json"]["format"], schema)

    def test_ollama_json_parser_repairs_only_invalid_source_backslash_escapes(self):
        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"message": {"content": r'{"claims":[{"text":"stocks\a sharply", "citations":["DOC_00001"]}]}'}}

        with patch("agents.ollama_client.requests.post", return_value=Response()):
            result = OllamaClient().generate("prompt", json_mode=True)
        self.assertEqual(result["claims"][0]["text"], "stocks\\a sharply")


if __name__ == "__main__":
    unittest.main()
