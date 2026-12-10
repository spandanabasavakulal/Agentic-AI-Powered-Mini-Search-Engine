import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents.diagnostics import safe_error_message, supported_document_ids_from_analysis


class SearchState(TypedDict, total=False):
    query: str
    understanding: dict
    documents: list
    retrieved_ids: list
    keyword_candidate_ids: list
    ranked_documents: list
    analysis: str
    answer: str
    timings: dict
    errors: list
    status: list
    agent_telemetry: dict
    minimum_relevance: float
    semantic_enabled: bool
    query_context: dict
    context_exclusions: list
    context_exclusion_count: int


def _telemetry(state, name, details):
    return {**state.get("agent_telemetry", {}), name: details}


def build_workflow(query_agent, retrieval_agent, ranking_agent, analysis_agent, answer_agent):
    def understand(state):
        started = time.perf_counter()
        result = query_agent.understand_query(state["query"])
        duration = (time.perf_counter() - started) * 1000
        fallback = bool(result.get("used_fallback"))
        return {
            "understanding": result,
            "agent_telemetry": _telemetry(state, "Query Understanding Agent", {
                "status": "fallback" if fallback else "completed",
                "duration_ms": duration,
                "details": "Original query and controlled aliases retained." if fallback else "Intent, topic, and safe retrieval aliases produced.",
                "error": result.get("fallback_error", "") if fallback else "",
                "diagnostics": {
                    "input": {"query_characters": len(state["query"])},
                    "output": {
                        "used_fallback": fallback,
                        "keyword_count": len(result.get("keywords", [])),
                        "safe_expansion_characters": len(result.get("expanded_query", "")),
                        "model_expansion_characters": len(result.get("model_expansion", "")),
                        "query_context": result.get("query_context", {}),
                    },
                },
            }),
            "status": state.get("status", []) + ["Query understanding complete"],
        }

    def retrieve(state):
        started = time.perf_counter()
        try:
            result = retrieval_agent.retrieve(state["query"])
            duration = (time.perf_counter() - started) * 1000
            count = len(result.get("keyword_candidate_ids", []))
            return {
                **result,
                "timings": {**state.get("timings", {}), "keyword": result.get("retrieval_time", duration / 1000)},
                "agent_telemetry": _telemetry(state, "Document Retrieval Agent", {
                    "status": "completed",
                    "duration_ms": duration,
                    "details": f"Retrieved {count} original-query keyword candidates.",
                    "error": "",
                    "diagnostics": {
                        "input": {"query_characters": len(state["query"])},
                        "output": {
                            "candidate_count": count,
                            "candidate_document_ids": result.get("keyword_candidate_ids", []),
                            "article_records": len(result.get("documents", [])),
                        },
                    },
                }),
                "status": state.get("status", []) + ["Document retrieval complete"],
            }
        except Exception as error:
            duration = (time.perf_counter() - started) * 1000
            message = safe_error_message(error)
            return {
                "documents": [], "keyword_candidate_ids": [], "timings": state.get("timings", {}),
                "errors": state.get("errors", []) + [f"Document Retrieval Agent: {message}"],
                "agent_telemetry": _telemetry(state, "Document Retrieval Agent", {
                    "status": "error", "duration_ms": duration, "details": "Keyword retrieval failed.", "error": message,
                    "diagnostics": {"input": {"query_characters": len(state.get("query", ""))}, "output": {"candidate_count": 0}},
                }),
                "status": state.get("status", []) + ["Document retrieval failed"],
            }

    def rank(state):
        started = time.perf_counter()
        try:
            result = ranking_agent.rank(
                state["query"],
                state.get("keyword_candidate_ids", []),
                minimum_relevance=state.get("minimum_relevance", 0.10),
                semantic_enabled=state.get("semantic_enabled", True),
            )
            ranked = result["ranked_documents"]
            semantic_error = result.get("semantic_error")
            duration = (time.perf_counter() - started) * 1000
            status = "fallback" if semantic_error else "completed"
            return {
                "ranked_documents": ranked,
                "retrieved_ids": [doc["document_id"] for doc in ranked],
                "synonym_queries": result["synonym_queries"],
                "minimum_relevance": result["minimum_relevance"],
                "semantic_enabled": result["semantic_enabled"],
                "semantic_error": semantic_error,
                "query_context": result.get("query_context", {}),
                "context_exclusions": result.get("context_exclusions", []),
                "context_exclusion_count": result.get("context_exclusion_count", 0),
                "timings": {
                    **state.get("timings", {}),
                    "tfidf": result["lexical_time"],
                    "hybrid_ranking": result["ranking_time"],
                },
                "agent_telemetry": _telemetry(state, "Ranking Agent", {
                    "status": status,
                    "duration_ms": duration,
                    "details": f"{len(ranked)} results passed threshold {result['minimum_relevance']:.2f}; semantic {'enabled' if result['semantic_enabled'] else 'disabled'}.",
                    "error": semantic_error or "",
                    "diagnostics": {
                        "input": {
                            "query_characters": len(state["query"]),
                            "candidate_ids": state.get("keyword_candidate_ids", []),
                            "minimum_relevance": result["minimum_relevance"],
                            "semantic_enabled": state.get("semantic_enabled", True),
                        },
                        "output": {
                            "ranked_document_ids": [doc["document_id"] for doc in ranked],
                            "relevance_scores": {doc["document_id"]: round(doc["relevance_score"], 4) for doc in ranked},
                            "semantic_fallback": bool(semantic_error),
                            "context_exclusions": result.get("context_exclusions", []),
                            "context_exclusion_count": result.get("context_exclusion_count", 0),
                        },
                    },
                }),
                "status": state.get("status", []) + ["Relevance threshold applied", "Ranking complete"],
            }
        except Exception as error:
            duration = (time.perf_counter() - started) * 1000
            message = safe_error_message(error)
            return {
                "ranked_documents": [], "retrieved_ids": [], "semantic_error": None,
                "timings": {**state.get("timings", {}), "hybrid_ranking": duration / 1000},
                "errors": state.get("errors", []) + [f"Ranking Agent: {message}"],
                "agent_telemetry": _telemetry(state, "Ranking Agent", {
                    "status": "error", "duration_ms": duration, "details": "Ranking failed.", "error": message,
                    "diagnostics": {
                        "input": {"query_characters": len(state.get("query", "")), "candidate_count": len(state.get("keyword_candidate_ids", []))},
                        "output": {"ranked_document_ids": [], "relevance_scores": {}},
                    },
                }),
                "status": state.get("status", []) + ["Ranking failed"],
            }

    def analyze(state):
        started = time.perf_counter()
        docs = state.get("ranked_documents", [])
        try:
            analysis = analysis_agent.analyze(state["query"], docs)
            duration = (time.perf_counter() - started) * 1000
            agent_status = getattr(analysis_agent, "last_status", "completed")
            error = safe_error_message(getattr(analysis_agent, "last_error", "")) if getattr(analysis_agent, "last_error", "") else ""
            agent_diagnostics = getattr(analysis_agent, "last_diagnostics", {})
            return {
                "analysis": analysis,
                "agent_telemetry": _telemetry(state, "Content Analysis Agent", {
                    "status": agent_status, "duration_ms": duration,
                    "details": f"Analyzed {len(docs)} threshold-passing articles." if docs else "Skipped because no article passed the relevance threshold.",
                    "error": error,
                    "diagnostics": {
                        "input": {
                            "query_characters": len(state["query"]),
                            "document_ids": [str(doc["document_id"]) for doc in docs],
                            "relevance_scores": {str(doc["document_id"]): round(float(doc["relevance_score"]), 4) for doc in docs},
                        },
                        "output": {
                            "analysis_characters": agent_diagnostics.get("analysis_chars", len(analysis)),
                            "cited_document_ids": agent_diagnostics.get("cited_document_ids", []),
                        },
                    },
                }),
                "errors": state.get("errors", []) + ([f"Content Analysis Agent: {error}"] if error else []),
                "status": state.get("status", []) + ["Content analysis complete"],
            }
        except Exception as error:
            duration = (time.perf_counter() - started) * 1000
            message = safe_error_message(error)
            return {
                "analysis": "Content analysis failed.",
                "agent_telemetry": _telemetry(state, "Content Analysis Agent", {
                    "status": "error", "duration_ms": duration, "details": "Article analysis failed.", "error": message,
                    "diagnostics": {"input": {"document_ids": [str(doc["document_id"]) for doc in docs]}, "output": {"analysis_characters": 0}},
                }),
                "errors": state.get("errors", []) + [f"Content Analysis Agent: {message}"],
                "status": state.get("status", []) + ["Content analysis failed"],
            }

    def answer(state):
        started = time.perf_counter()
        ranked_docs = state.get("ranked_documents", [])
        supported_ids = set(supported_document_ids_from_analysis(state.get("analysis", "")))
        analysis_status = state.get("agent_telemetry", {}).get("Content Analysis Agent", {}).get("status")
        docs = (
            ranked_docs
            if analysis_status in {"fallback", "error"}
            else [doc for doc in ranked_docs if str(doc["document_id"]) in supported_ids]
        )
        try:
            answer_text = answer_agent.generate(state["query"], state.get("analysis", ""), docs)
            duration = (time.perf_counter() - started) * 1000
            agent_status = getattr(answer_agent, "last_status", "completed")
            error = safe_error_message(getattr(answer_agent, "last_error", "")) if getattr(answer_agent, "last_error", "") else ""
            agent_diagnostics = getattr(answer_agent, "last_diagnostics", {})
            return {
                "answer": answer_text,
                "agent_telemetry": _telemetry(state, "Answer Generation Agent", {
                    "status": agent_status, "duration_ms": duration,
                    "details": "Generated answer from threshold-passing evidence." if docs else "No answer generation call needed; there were no relevant articles.",
                    "error": error,
                    "diagnostics": {
                        "input": {
                            "query_characters": len(state["query"]),
                            "document_ids": [str(doc["document_id"]) for doc in docs],
                            "excluded_irrelevant_document_ids": [
                                str(doc["document_id"]) for doc in ranked_docs
                                if str(doc["document_id"]) not in supported_ids
                            ],
                            "relevance_scores": {str(doc["document_id"]): round(float(doc["relevance_score"]), 4) for doc in docs},
                            "analysis_characters": len(state.get("analysis", "")),
                            "evidence_characters": agent_diagnostics.get("evidence_chars", 0),
                        },
                        "output": {
                            "answer_characters": agent_diagnostics.get("answer_chars", len(answer_text)),
                            "cited_document_ids": agent_diagnostics.get("cited_document_ids", []),
                            "factual_statement_count": agent_diagnostics.get("factual_statement_count", 0),
                            "discarded_claim_count": agent_diagnostics.get("discarded_claim_count", 0),
                            "response_keys": agent_diagnostics.get("response_keys", []),
                            "discard_reasons": agent_diagnostics.get("discard_reasons", []),
                        },
                    },
                }),
                "errors": state.get("errors", []) + ([f"Answer Generation Agent: {error}"] if error else []),
                "status": state.get("status", []) + ["Answer generation complete"],
            }
        except Exception as error:
            duration = (time.perf_counter() - started) * 1000
            message = safe_error_message(error)
            return {
                "answer": "Answer generation failed.",
                "agent_telemetry": _telemetry(state, "Answer Generation Agent", {
                    "status": "error", "duration_ms": duration, "details": "Answer generation failed.", "error": message,
                    "diagnostics": {"input": {"document_ids": [str(doc["document_id"]) for doc in docs]}, "output": {"answer_characters": 0, "cited_document_ids": []}},
                }),
                "errors": state.get("errors", []) + [f"Answer Generation Agent: {message}"],
                "status": state.get("status", []) + ["Answer generation failed"],
            }

    graph = StateGraph(SearchState)
    graph.add_node("understand", understand)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rank", rank)
    graph.add_node("analyze", analyze)
    graph.add_node("answer", answer)
    graph.add_edge(START, "understand")
    graph.add_edge("understand", "retrieve")
    graph.add_edge("retrieve", "rank")
    graph.add_edge("rank", "analyze")
    graph.add_edge("analyze", "answer")
    graph.add_edge("answer", END)
    return graph.compile()
