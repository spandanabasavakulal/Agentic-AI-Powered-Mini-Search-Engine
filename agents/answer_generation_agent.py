"""Generate concise answers from explicitly supported article evidence."""
import html
import re

from agents.diagnostics import cited_document_ids, evidence_classifications_from_analysis, safe_error_message
from agents.ollama_client import OllamaClient


NO_RESULTS = "No sufficiently relevant articles found in the dataset."

_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "citations"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["claims"],
    "additionalProperties": False,
}


def _article_excerpt_fallback(documents, classification_by_id):
    """Show source text verbatim if the answer model cannot return validated claims."""
    excerpts = []
    for document in documents:
        document_id = str(document["document_id"])
        text = re.sub(r"\s+", " ", str(document.get("text", ""))).strip()
        if document_id in classification_by_id and text:
            excerpts.append((document_id, text, classification_by_id[document_id]))
    if not excerpts:
        return "", []
    lines = [f'- "{text}" [{document_id}]' for document_id, text, _ in excerpts]
    if any(level == "partial" for _, _, level in excerpts):
        lines.extend([
            "",
            "**Evidence level: Partial.** These source excerpts are limited to the cited articles and do not establish "
            "a complete answer at the query's requested scope.",
        ])
    answer = "**Showing classified source excerpts because the answer model output could not be validated.**\n\n" + "\n".join(lines)
    return answer, excerpts


def _deduplicate_claims(claims):
    """Collapse repeated facts from the analysis and article excerpts."""
    unique = []
    for claim in claims:
        text, level, ids = claim
        tokens = set(re.findall(r"[a-z0-9]+", text.casefold()))
        duplicate_index = None
        for index, (other_text, _, other_ids) in enumerate(unique):
            if set(ids) != set(other_ids):
                continue
            other_tokens = set(re.findall(r"[a-z0-9]+", other_text.casefold()))
            denominator = min(len(tokens), len(other_tokens)) or 1
            if len(tokens & other_tokens) / denominator >= 0.78:
                duplicate_index = index
                if len(tokens) > len(other_tokens):
                    unique[index] = claim
                break
        if duplicate_index is None:
            unique.append(claim)
    return unique[:5]


class AnswerGenerationAgent:
    def __init__(self, client=None):
        self.client = client or OllamaClient(timeout=180)
        self.last_status = "not run"
        self.last_error = ""
        self.last_diagnostics = {}

    def generate(self, query, analysis, documents):
        if not documents:
            self.last_status = "skipped"
            self.last_error = ""
            self.last_diagnostics = {
                "input_document_ids": [],
                "analysis_chars": len(analysis or ""),
                "evidence_chars": 0,
                "answer_chars": len(NO_RESULTS),
                "cited_document_ids": [],
                "discarded_claim_count": 0,
            }
            return NO_RESULTS

        evidence = "\n".join(
            f"[{doc['document_id']}] (relevance {doc['relevance_score']:.3f}) {doc['text']}"
            for doc in documents
        )
        allowed_ids = {str(doc["document_id"]) for doc in documents}
        classification_by_id = evidence_classifications_from_analysis(analysis)
        prompt = (
            "Answer using only the complete Content Analysis, including its verbatim SOURCE_TEXT excerpts. Return one JSON object "
            "with this schema: {\"claims\":[{\"text\":\"one exact sentence copied verbatim from one article\", "
            "\"citations\":[\"ID_FROM_ALLOWED_LIST\"]}]}. "
            "Use an empty claims array when no article supports any part of the query. Do not include prose outside "
            "the JSON object. The schema value is a placeholder; never copy it. Use only IDs from the explicit "
            f"allowed list: {', '.join(sorted(allowed_ids))}.\n\n"
            "Each claim must contain one factual sentence copied verbatim from exactly one supplied article. Do not "
            "paraphrase, combine articles, or add words to that sentence. Cite only that article. The sentence itself "
            "is the supporting evidence and must occur exactly in its article after whitespace and HTML-entity "
            "normalization. Omit claims that cannot be copied as a source sentence. Use "
            "only document IDs supplied below, and only articles Content Analysis classifies DIRECT or PARTIAL. "
            "Preserve the article's people, places, numbers, dates, scope, and relationships exactly. Never merge "
            "facts from separate stories. DIRECT evidence addresses the requested subject at its scope. PARTIAL "
            "evidence is narrower or contextual: label the claim partial and do not present it as proof of a broader "
            "condition. For broad global or overall queries, regional indicators are partial evidence and cannot "
            "establish a global trend. Do not treat topical association, semantic similarity, or a named organization "
            "as evidence by itself. Do not add causes, background, limitations containing new facts, or speculation. "
            "Return up to five distinct supported claims and use multiple eligible document IDs when they provide "
            "non-duplicate evidence. Do not stop after one claim if other supplied articles contain separate facts "
            "that answer the question. Keep claims tied to their own source.\n\n"
            f"Question: {query}\n\nComplete Content Analysis:\n{analysis}"
        )

        try:
            result = self.client.generate(prompt, json_mode=True, json_schema=_ANSWER_SCHEMA, max_tokens=450)
            if not isinstance(result, dict):
                raise ValueError("Answer model returned an invalid JSON structure")

            accepted_claims = []
            discarded_claim_count = 0
            discarded_reasons = []
            claim_validation_diagnostics = []
            raw_claims = result.get("claims", result.get("supported_claims", []))
            if not isinstance(raw_claims, list):
                raise ValueError("Answer model returned claims in an invalid format")
            for claim in raw_claims:
                if isinstance(claim, str):
                    text = re.sub(r"\s+", " ", claim).strip()
                    citations = cited_document_ids(text)
                elif isinstance(claim, dict):
                    text = re.sub(r"\s+", " ", str(claim.get("text", claim.get("claim", "")))).strip()
                    citations = claim.get("citations", claim.get("citation", claim.get("sources", [])))
                    # Some Ollama JSON responses place the source list under an
                    # empty/whitespace key. Accept that format only when its
                    # value contains explicit document IDs; the ordinary
                    # allowed-ID and DIRECT/PARTIAL checks below still apply.
                    if not citations:
                        citations = [
                            value for key, value in claim.items()
                            if str(key).strip().casefold() not in {"text", "claim"}
                            and cited_document_ids(str(value))
                        ]
                else:
                    discarded_claim_count += 1
                    discarded_reasons.append("claim is neither text nor object")
                    continue
                if isinstance(citations, str):
                    citations = [citations]
                if not citations:
                    citations = cited_document_ids(text)
                if not text or not isinstance(citations, list):
                    discarded_claim_count += 1
                    discarded_reasons.append("missing claim text or citations are not a list")
                    continue
                normalized_ids = []
                for citation in citations:
                    found_ids = cited_document_ids(str(citation))
                    normalized_ids.extend(found_ids or [str(citation).strip().strip("[]")])
                valid_ids = list(dict.fromkeys(
                    document_id for document_id in normalized_ids
                    if document_id in allowed_ids
                    and classification_by_id.get(document_id) in {"direct", "partial"}
                ))
                if len(valid_ids) != 1:
                    valid_ids = []
                    discarded_reasons.append("claim must cite exactly one classified source article")
                elif not self._claim_is_verbatim(text, valid_ids[0], documents):
                    valid_ids = []
                    discarded_reasons.append("claim text is not verbatim in its cited article")
                claim_validation_diagnostics.append({
                    "claim_type": "object" if isinstance(claim, dict) else "text",
                    "claim_fields": sorted(str(key) for key in claim.keys()) if isinstance(claim, dict) else [],
                    "citation_forms": [str(value)[:100] for value in citations],
                    "normalized_ids": normalized_ids,
                    "classified_levels": {doc_id: classification_by_id.get(doc_id) for doc_id in normalized_ids},
                    "accepted_ids": valid_ids,
                })
                # Factual statements without valid source IDs never reach the UI.
                if not valid_ids:
                    discarded_claim_count += 1
                    discarded_reasons.append("claim has no citation matching classified article IDs")
                    continue
                if cited_document_ids(text) and not set(cited_document_ids(text)).issubset(allowed_ids):
                    discarded_claim_count += 1
                    discarded_reasons.append("claim text contains an unknown document ID")
                    continue
                # Derive evidence strength from Content Analysis; the generator
                # cannot upgrade a PARTIAL source to DIRECT by mislabeling it.
                level = (
                    "partial"
                    if any(classification_by_id[document_id] == "partial" for document_id in valid_ids)
                    else "direct"
                )
                accepted_claims.append((text, level, valid_ids))

            accepted_claims = _deduplicate_claims(accepted_claims)
            model_claims_validated = bool(accepted_claims)
            if not model_claims_validated:
                answer, fallback_excerpts = _article_excerpt_fallback(documents, classification_by_id)
                self.last_status = "fallback"
                self.last_error = "No answer claims passed citation validation."
                if not answer:
                    answer = "Relevant articles passed the threshold, but neither the answer nor analysis produced citation-valid claims. Inspect the retrieved article evidence below."
            else:
                lines = [
                    f"- {text} {' '.join(f'[{document_id}]' for document_id in ids)}"
                    for text, _, ids in accepted_claims
                ]
                covered_ids = {document_id for _, _, ids in accepted_claims for document_id in ids}
                additional_evidence = [
                    doc for doc in documents
                    if str(doc["document_id"]) not in covered_ids
                    and classification_by_id.get(str(doc["document_id"])) in {"direct", "partial"}
                ][:max(0, 5 - len(covered_ids))]
                if additional_evidence:
                    lines.extend(["", "**Additional classified article evidence (verbatim):**"])
                    for doc in additional_evidence:
                        document_id = str(doc["document_id"])
                        level = classification_by_id[document_id].upper()
                        source_text = re.sub(r"\s+", " ", str(doc.get("text", ""))).strip()
                        if source_text:
                            lines.append(f'- [{level}] "{source_text}" [{document_id}]')
                if (
                    any(level == "partial" for _, level, _ in accepted_claims)
                    or any(classification_by_id.get(str(doc["document_id"])) == "partial" for doc in additional_evidence)
                ):
                    lines.extend([
                        "",
                        "**Evidence level: Partial.** These articles provide narrower context and do not establish "
                        "a complete answer at the query's requested scope.",
                    ])
                answer = "\n".join(lines)

            if model_claims_validated:
                self.last_status = "completed"
                self.last_error = ""
            self.last_diagnostics = {
                "input_document_ids": sorted(allowed_ids),
                "analysis_chars": len(analysis or ""),
                "evidence_chars": len(evidence),
                "answer_chars": len(answer),
                "cited_document_ids": cited_document_ids(answer),
                "factual_statement_count": len(accepted_claims),
                "discarded_claim_count": discarded_claim_count,
                "response_keys": sorted(result.keys()),
                "discard_reasons": discarded_reasons,
                "claim_validation": claim_validation_diagnostics,
                "fallback_excerpt_count": len(fallback_excerpts) if not model_claims_validated else 0,
            }
            return answer
        except Exception as error:
            self.last_status = "fallback"
            self.last_error = safe_error_message(error)
            self.last_diagnostics = {
                "input_document_ids": sorted(allowed_ids),
                "analysis_chars": len(analysis or ""),
                "evidence_chars": len(evidence),
                "answer_chars": 0,
                "cited_document_ids": [],
                "discarded_claim_count": 0,
            }
            fallback_answer, fallback_excerpts = _article_excerpt_fallback(documents, classification_by_id)
            if fallback_answer:
                self.last_diagnostics.update({
                    "answer_chars": len(fallback_answer),
                    "cited_document_ids": cited_document_ids(fallback_answer),
                    "fallback_excerpt_count": len(fallback_excerpts),
                })
                return fallback_answer
            return (
                f"{getattr(self.client, 'provider', 'Ollama').title()} could not generate a cited answer ({self.last_error}). "
                "The supplied articles passed the relevance threshold, but I cannot safely summarize them without the model."
            )

    @staticmethod
    def _claim_is_verbatim(claim, document_id, documents):
        def normalize(value):
            return re.sub(r"\s+", " ", html.unescape(str(value))).strip().casefold()

        normalized_claim = normalize(claim)
        for document in documents:
            if str(document["document_id"]) == document_id:
                source = normalize(document.get("text", ""))
                return bool(normalized_claim) and normalized_claim in source
        return False
