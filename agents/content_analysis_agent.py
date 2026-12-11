import re

from agents.ollama_client import OllamaClient
from agents.diagnostics import (
    cited_document_ids,
    evidence_labels_from_analysis,
    safe_error_message,
)
from search_engine.preprocessing import preprocess_text
from search_engine.query_context import article_evidence_gate, query_context


def _apply_scope_guard(query, documents, analysis):
    """Downgrade direct labels when the source does not cover a broad query scope."""
    broad_markers = {"global", "world", "worldwide", "overall", "aggregate"}
    query_terms = set(preprocess_text(query))
    requested_scope = query_terms & broad_markers
    if not requested_scope:
        return analysis
    core_terms = query_terms - broad_markers
    text_by_id = {
        str(document["document_id"]): str(document.get("text", ""))
        for document in documents
    }
    adjusted = analysis
    for document_id, text in text_by_id.items():
        article_terms = set(preprocess_text(text))
        has_scope = bool(article_terms & requested_scope)
        has_topic = not core_terms or core_terms.issubset(article_terms)
        if has_scope and has_topic:
            continue
        pattern = rf"(?m)^(.*\b{document_id}\b\]?\s*[-:]\s*)DIRECT(?:\s*[-:].*)?$"
        adjusted = re.sub(
            pattern,
            r"\1PARTIAL - narrower source scope does not establish the broad query condition",
            adjusted,
            count=1,
            flags=re.IGNORECASE,
        )
    return adjusted


def _ground_analysis_output(query, analysis, documents):
    """Keep model classifications, then construct facts only from verbatim articles."""
    valid_ids = {str(document["document_id"]) for document in documents}
    classifications = {
        document_id: label
        for document_id, label in evidence_labels_from_analysis(analysis).items()
        if document_id in valid_ids
    }

    lines = ["Article evidence classifications:"]
    effective_classifications = dict(classifications)
    for document in documents:
        document_id = str(document["document_id"])
        label = classifications.get(document_id, "UNCLASSIFIED")
        gate = article_evidence_gate(query, document.get("text", ""))
        if not gate["eligible"]:
            label = "IRRELEVANT"
            effective_classifications[document_id] = "irrelevant"
        elif label == "DIRECT" and gate.get("evidence_ceiling") == "PARTIAL":
            label = "PARTIAL"
            effective_classifications[document_id] = "PARTIAL"
        lines.append(f"[{document_id}] - {label}")
    eligible = [
        document for document in documents
        if effective_classifications.get(str(document["document_id"])) in {"DIRECT", "PARTIAL"}
    ]
    if eligible:
        lines.extend(["", "Verbatim article evidence:"])
        for document in eligible:
            document_id = str(document["document_id"])
            text = re.sub(r"\s+", " ", str(document.get("text", ""))).strip()
            if text:
                lines.append(f"[{document_id}] - SOURCE_TEXT: {text}")
    return "\n".join(lines)


class ContentAnalysisAgent:
    def __init__(self, client=None):
        self.client = client or OllamaClient()
        self.last_status = "not run"
        self.last_error = ""
        self.last_diagnostics = {}

    def analyze(self, query, documents):
        if not documents:
            self.last_status = "skipped"
            self.last_error = ""
            self.last_diagnostics = {"input_document_ids": [], "analysis_chars": 0, "cited_document_ids": []}
            return "No sufficiently relevant articles found in the dataset."
        evidence = "\n".join(
            f"[{d['document_id']}] (relevance {d['relevance_score']:.3f}) {d['text']}"
            for d in documents
        )
        prompt = (
            "You are the evidence analyst for a news search system. Classify every supplied article using the whole "
            "article text and the requested topic's scope, not its ranking score. Identify the sport, competition "
            "scope, and requested evidence aspect before deciding. A clear sport mismatch, domestic-only evidence "
            "for an international competition question, or no concrete preparation evidence for a how-preparing "
            "question is IRRELEVANT even if terms overlap. DIRECT means the article's main "
            "facts address the requested subject at the requested scope. PARTIAL means it contains a concrete, "
            "useful related fact but covers only a narrower region, subtopic, or aspect. IRRELEVANT means a word, "
            "entity, organization, category, or semantic association overlaps without substantive evidence for the "
            "request. Name overlap alone is not partial relevance.\n\n"
            "Scope matters: evidence about one region, company, or country must not be described as proof of a "
            "global or overall condition. For a broad global-economy query, a regional or national economic indicator "
            "can be PARTIAL context only; a global bank's unrelated personnel story is IRRELEVANT. State this scope "
            "limit explicitly. Do not infer causes, trends, or aggregate conditions from narrower evidence.\n\n"
            "For each article, output one line in this exact form: [DOC_00001] - DIRECT|PARTIAL|IRRELEVANT - reason. "
            "Replace DOC_00001 with the exact five-digit document ID shown for that article; never shorten or invent an ID. "
            "Then summarize only concrete facts supported by DIRECT or PARTIAL articles, preserving the scope and "
            "citing each fact with its own source ID. Keep direct and partial findings separate. If no item supports "
            "any part, state that no sufficiently relevant articles were found. Do not add outside facts.\n\n"
            f"User query: {query}\n\nRanked AG News excerpts:\n{evidence}"
        )
        try:
            answer = self.client.generate(prompt)
            answer = _apply_scope_guard(query, documents, answer)
            answer = _ground_analysis_output(query, answer, documents)
            self.last_status = "completed"
            self.last_error = ""
            self.last_diagnostics = {
                "input_document_ids": [str(d["document_id"]) for d in documents],
                "query_context": query_context(query),
                "analysis_chars": len(answer),
                "cited_document_ids": cited_document_ids(answer),
            }
            return answer
        except Exception as error:
            self.last_status = "fallback"
            self.last_error = safe_error_message(error)
            self.last_diagnostics = {
                "input_document_ids": [str(d["document_id"]) for d in documents],
                "analysis_chars": 0,
                "cited_document_ids": [],
            }
            provider = getattr(self.client, "provider", "ollama")
            failure = "Ollama is unavailable" if provider == "ollama" else f"{provider.title()} is unavailable"
            return f"Article analysis could not be generated because {failure} ({self.last_error}). Only articles that passed the relevance threshold were supplied."
