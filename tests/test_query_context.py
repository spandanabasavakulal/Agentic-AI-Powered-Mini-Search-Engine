import unittest

import pandas as pd

from agents.answer_generation_agent import AnswerGenerationAgent, NO_RESULTS
from agents.content_analysis_agent import _ground_analysis_output
from agents.query_understanding_agent import QueryUnderstandingAgent
from search_engine.query_context import article_evidence_gate, classify_query_intent, query_context
from search_engine.query_expansion import meaningful_expansion
from search_engine.tfidf_search import TFIDFSearch
from agents.ranking_agent import RankingAgent


class FixedSemanticSearch:
    error = None

    def score_documents(self, query, documents):
        return {str(document_id): 0.95 for document_id in documents["document_id"]}


class QueryContextRegressionTests(unittest.TestCase):
    query = "How are football teams preparing for international tournaments?"

    def test_query_understanding_context_distinguishes_soccer_and_american_football(self):
        soccer = query_context("How are soccer teams preparing for international tournaments?")
        american = query_context("How are American football teams preparing for international tournaments?")
        ambiguous_international = query_context(self.query)
        self.assertEqual(soccer["sports"], ["association_football"])
        self.assertEqual(american["sports"], ["american_football"])
        self.assertEqual(ambiguous_international["sports"], ["association_football"])
        self.assertIn("preparation", ambiguous_international["concepts"])
        self.assertEqual(ambiguous_international["original_query"], self.query)

    def test_baseball_and_basketball_keyword_overlap_is_rejected(self):
        baseball = "Braves Preparing for Postseason Run: Atlanta Braves prepare for the postseason."
        basketball = "NCAA Wins Right to Limit Tournaments involving Division I basketball teams."
        self.assertFalse(article_evidence_gate(self.query, baseball)["eligible"])
        self.assertFalse(article_evidence_gate(self.query, basketball)["eligible"])

    def test_american_football_is_not_association_football(self):
        article = "The NCAA college football team is preparing for its international championship."
        self.assertFalse(article_evidence_gate(self.query, article)["eligible"])
        explicit_query = "How are American football teams preparing for international tournaments?"
        self.assertTrue(article_evidence_gate(explicit_query, article)["eligible"])

    def test_domestic_tournament_does_not_answer_international_scope(self):
        query = "How are soccer teams preparing for international tournaments?"
        domestic = "The soccer club is preparing for its domestic league playoffs."
        self.assertFalse(article_evidence_gate(query, domestic)["eligible"])

    def test_shared_terms_without_preparation_evidence_are_rejected(self):
        article = "The soccer team reached the World Cup final after a late goal."
        gate = article_evidence_gate(self.query, article)
        self.assertFalse(gate["eligible"])
        self.assertIn("no concrete preparation", gate["reason"])

    def test_ranking_filters_context_mismatches_even_with_high_semantic_score(self):
        frame = pd.DataFrame([
            {"document_id": "DOC_00001", "category": "Sports", "text": "Braves Preparing for Postseason Run: Atlanta Braves preparing for the postseason."},
            {"document_id": "DOC_00002", "category": "Sports", "text": "NCAA basketball teams appear in a domestic tournament."},
            {"document_id": "DOC_00003", "category": "Sports", "text": "Soccer national teams prepare with tactics and friendly matches for the international tournament."},
        ])
        tfidf = TFIDFSearch()
        tfidf.build_index(frame)
        result = RankingAgent(tfidf, FixedSemanticSearch()).rank(self.query, minimum_relevance=0, semantic_enabled=True)
        self.assertEqual([item["document_id"] for item in result["ranked_documents"]], ["DOC_00003"])
        self.assertEqual({item["document_id"] for item in result["context_exclusions"]}, {"DOC_00001", "DOC_00002"})

    def test_content_analysis_cannot_upgrade_mismatched_article_to_direct(self):
        docs = [{"document_id": "DOC_00001", "text": "Braves preparing for baseball postseason."}]
        result = _ground_analysis_output(self.query, "[DOC_00001] - DIRECT - this says prepare.", docs)
        self.assertIn("[DOC_00001] - IRRELEVANT", result)
        self.assertNotIn("SOURCE_TEXT", result)

    def test_no_eligible_evidence_yields_clear_no_results_answer(self):
        output = AnswerGenerationAgent().generate(self.query, "", [])
        self.assertEqual(output, NO_RESULTS)

    def test_citation_validation_still_requires_exact_source_sentence(self):
        from agents.answer_generation_agent import AnswerGenerationAgent

        doc = {"document_id": "DOC_12345", "text": "Soccer teams prepare for the tournament.", "relevance_score": 0.9}
        agent = AnswerGenerationAgent(client=type("Client", (), {"generate": lambda *args, **kwargs: {
            "claims": [{"text": "Soccer teams prepare for an international tournament.", "citations": ["DOC_12345"]}]
        }})())
        result = agent.generate("soccer tournament", "[DOC_12345] - DIRECT", [doc])
        self.assertEqual(agent.last_status, "fallback")
        self.assertNotIn("prepare for an international tournament.", result)

    def test_intent_is_normalized_from_request_form_not_model_guess(self):
        class ModelGuess:
            def generate(self, *args, **kwargs):
                return {"intent": "investigation", "topic": "business", "keywords": [], "entities": []}

        query = "How are global stock markets responding to economic uncertainty?"
        result = QueryUnderstandingAgent(ModelGuess()).understand_query(query)
        self.assertEqual(result["intent"], "analytical")
        self.assertEqual(result["model_intent"], "investigation")
        self.assertEqual(result["topic"], "stock-market performance")
        self.assertIn("global scope", result["constraints"])
        self.assertEqual(result["requested_information"], "market movements in response to economic uncertainty")
        self.assertEqual(classify_query_intent("Compare AI and robotics developments"), "comparative")
        self.assertEqual(classify_query_intent("Investigate allegations of market fraud"), "investigative")
        self.assertEqual(classify_query_intent("Latest artificial intelligence news"), "informational")

    def test_market_aliases_exclude_ambiguous_share_and_stock_terms(self):
        aliases = meaningful_expansion("global stock markets responding to economic uncertainty")
        self.assertNotIn("shares", aliases)
        self.assertNotIn("stock", aliases)
        self.assertIn("stocks", aliases)

    def test_market_response_gate_rejects_company_activity_exchange_officials_and_market_share(self):
        query = "How are global stock markets responding to economic uncertainty?"
        irrelevant = [
            "HP approved a share repurchase plan and bought common shares back.",
            "American Stock Exchange officials may face civil charges over rule enforcement.",
            "Nokia gained mobile phone market share after price cuts and new handsets.",
        ]
        for article in irrelevant:
            with self.subTest(article=article):
                self.assertFalse(article_evidence_gate(query, article)["eligible"])

    def test_market_response_requires_market_movement_and_macro_evidence(self):
        query = "How are global stock markets responding to economic uncertainty?"
        article = "U.S. stocks advanced as record crude oil prices above $52 a barrel boosted energy stocks."
        gate = article_evidence_gate(query, article)
        self.assertTrue(gate["eligible"])
        self.assertEqual(gate["evidence_ceiling"], "PARTIAL")
        self.assertTrue(gate["context_supported"])

    def test_business_ranking_suppresses_share_buyback_and_exchange_officials(self):
        frame = pd.DataFrame([
            {"document_id": "DOC_10001", "category": "Business", "text": "American Stock Exchange officials may face civil charges over rule enforcement."},
            {"document_id": "DOC_10002", "category": "Business", "text": "HP approved a share repurchase plan and bought common shares back."},
            {"document_id": "DOC_10003", "category": "Business", "text": "Nokia gained mobile phone market share after price cuts and new handsets."},
            {"document_id": "DOC_10004", "category": "Business", "text": "U.S. stocks advanced as crude oil prices rose amid economic uncertainty."},
        ])
        tfidf = TFIDFSearch()
        tfidf.build_index(frame)
        result = RankingAgent(tfidf, FixedSemanticSearch()).rank(
            "How are global stock markets responding to economic uncertainty?",
            minimum_relevance=0.0,
            semantic_enabled=True,
        )
        self.assertEqual([row["document_id"] for row in result["ranked_documents"]], ["DOC_10004"])

    def test_high_semantic_score_without_lexical_or_context_support_is_not_enough(self):
        frame = pd.DataFrame([
            {"document_id": "DOC_10001", "category": "Sci/Tech", "text": "A local company announced a new marketing campaign."},
        ])
        tfidf = TFIDFSearch()
        tfidf.build_index(frame)
        result = RankingAgent(tfidf, FixedSemanticSearch()).rank(
            "Recent quantum physics discoveries", ["DOC_10001"], minimum_relevance=0.0, semantic_enabled=True,
        )
        self.assertEqual(result["ranked_documents"], [])

    def test_content_analysis_forces_stock_buyback_to_irrelevant(self):
        query = "How are global stock markets responding to economic uncertainty?"
        docs = [{"document_id": "DOC_10001", "text": "HP approved a share repurchase plan and bought common shares back."}]
        result = _ground_analysis_output(query, "[DOC_10001] - DIRECT - corporate share buyback", docs)
        self.assertIn("[DOC_10001] - IRRELEVANT", result)
        self.assertNotIn("SOURCE_TEXT", result)

    def test_technology_retrieval_requires_ai_or_robotics_development_evidence(self):
        query = "What are the latest developments in artificial intelligence and robotics?"
        relevant = "A robotics company announced a new autonomous platform this week."
        unrelated = "A mobile phone maker announced a new handset and increased its market share."
        legacy_programming = "Applications evolved from ML to branched languages and structured programming."
        relevant_gate = article_evidence_gate(query, relevant)
        self.assertTrue(relevant_gate["eligible"])
        self.assertEqual(relevant_gate["evidence_ceiling"], "PARTIAL")
        self.assertFalse(article_evidence_gate(query, unrelated)["eligible"])
        self.assertFalse(article_evidence_gate(query, legacy_programming)["eligible"])

    def test_content_analysis_cannot_call_undated_latest_evidence_direct(self):
        query = "What are the latest developments in artificial intelligence and robotics?"
        docs = [{"document_id": "DOC_10001", "text": "A robotics company announced a new autonomous platform this week."}]
        result = _ground_analysis_output(query, "[DOC_10001] - DIRECT - current new development", docs)
        self.assertIn("[DOC_10001] - PARTIAL", result)

    def test_world_affairs_context_keeps_global_scope_and_topic(self):
        context = query_context("International political and economic developments")
        self.assertEqual(context["domain"], "global_affairs")
        self.assertIn("international political", context["main_topic"])
        self.assertIn("international political/economic scope", context["constraints"])


if __name__ == "__main__":
    unittest.main()
