import time

from search_engine.query_expansion import concept_coverage, meaningful_expansion
from search_engine.semantic_search import OllamaSemanticSearch


class RankingAgent:
    """Thresholded hybrid retrieval from raw cosine scores, without probability calibration."""
    def __init__(self, tfidf_engine, semantic_search=None):
        self.engine = tfidf_engine
        self.documents = tfidf_engine.documents
        self.semantic_search = semantic_search or OllamaSemanticSearch()

    def rank(self, original_query, candidate_ids=(), top_k=10, minimum_relevance=0.12, semantic_enabled=True):
        started = time.perf_counter()
        lexical_scores, lexical_time = self.engine.score_all(original_query)

        aliases = meaningful_expansion(original_query)
        alias_scores = {}
        alias_time = 0.0
        for alias in aliases:
            scores, elapsed = self.engine.score_all(alias)
            alias_time += elapsed
            for doc_id, score in scores.items():
                alias_scores[doc_id] = max(alias_scores.get(doc_id, 0.0), score)

        semantic_scores = self.semantic_search.score_documents(original_query, self.documents) if semantic_enabled else None
        candidate_set = set(map(str, candidate_ids))
        records = []
        for _, article in self.documents.iterrows():
            doc_id = str(article["document_id"])
            text = str(article["text"])
            coverage = concept_coverage(original_query, text, aliases)
            original_lexical = lexical_scores.get(doc_id, 0.0)
            synonym_lexical = alias_scores.get(doc_id, 0.0)
            # Synonym evidence helps recall but is discounted so the user's wording
            # remains the strongest lexical signal.
            raw_lexical = max(original_lexical, 0.80 * synonym_lexical)
            semantic_score = semantic_scores.get(doc_id) if semantic_scores is not None else None
            semantic_candidate = semantic_score is not None and semantic_score >= 0.60
            if doc_id not in candidate_set and synonym_lexical <= 0 and not semantic_candidate:
                continue
            # For identified concepts (AI/ML and stock market), require an exact
            # alias. Generic semantic retrieval may recover paraphrases with high
            # embedding similarity even when the exact query words are absent.
            if coverage <= 0 and (aliases or not semantic_candidate):
                continue
            if semantic_score is None:
                relevance = raw_lexical
            elif raw_lexical <= 0:
                relevance = 0.20 * semantic_score
            else:
                relevance = 0.95 * raw_lexical + 0.05 * semantic_score

            if relevance < minimum_relevance:
                continue

            candidate = doc_id in candidate_set
            if semantic_score is None:
                method = "TF-IDF"
                reason = f"Original-query TF-IDF cosine {original_lexical:.3f}; best synonym cosine {synonym_lexical:.3f} (discounted 20%); {coverage:.0%} concept coverage."
            elif raw_lexical <= 0:
                method = "semantic"
                reason = f"Ollama cosine {semantic_score:.3f}; semantic-only candidates require cosine >= 0.600; {coverage:.0%} literal query-term coverage."
            elif raw_lexical > 0:
                method = "hybrid"
                reason = f"95% raw lexical cosine {raw_lexical:.3f} + 5% Ollama cosine {semantic_score:.3f}; original query {original_lexical:.3f}, best synonym {synonym_lexical:.3f} (discounted 20%); {coverage:.0%} concept coverage."
            else:
                method = "semantic + lexical coverage"
                reason = f"Ollama cosine {semantic_score:.3f} with {coverage:.0%} query-concept coverage; TF-IDF lexical score {raw_lexical:.3f}."
            records.append({
                "document_id": doc_id,
                "category": article["category"],
                "text": text,
                "score": float(relevance),
                "relevance_score": float(relevance),
                "lexical_score": float(raw_lexical),
                "original_query_score": float(original_lexical),
                "synonym_query_score": float(synonym_lexical),
                "semantic_score": float(semantic_score) if semantic_score is not None else None,
                "concept_coverage": float(coverage),
                "retrieval_method": method,
                "relevance_explanation": reason,
            })

        records.sort(key=lambda row: (-row["relevance_score"], row["document_id"]))
        elapsed = time.perf_counter() - started
        return {
            "ranked_documents": records[:top_k],
            "ranking_time": elapsed,
            "lexical_time": lexical_time + alias_time,
            "semantic_enabled": semantic_scores is not None,
            "semantic_error": self.semantic_search.error if semantic_enabled and semantic_scores is None else None,
            "minimum_relevance": float(minimum_relevance),
            "synonym_queries": aliases,
        }
