"""Safe, compact agent diagnostics; never store prompts or credentials."""
import re


_REDACTIONS = (
    (re.compile(r"(?i)(api[_-]?key|access[_-]?token|refresh[_-]?token|password|secret)\s*[:=]\s*([^\s,;]+)"), r"\1=[redacted]"),
    (re.compile(r"(?i)bearer\s+[a-z0-9._~+/-]+=*"), "Bearer [redacted]"),
    (re.compile(r"(?i)\bsk-[a-z0-9_-]{8,}"), "[redacted-key]"),
    (re.compile(r"(https?://)[^/@\s]+:[^/@\s]+@"), r"\1[redacted]@"),
)


def safe_error_message(error, limit=500):
    message = str(error)
    for pattern, replacement in _REDACTIONS:
        message = pattern.sub(replacement, message)
    return message[:limit]


def cited_document_ids(text):
    # Normalize common model formatting variants (DOC099, DOC-099, DOC 099)
    # to the dataset's canonical citation form.
    found = re.findall(r"\bDOC[_ -]?(\d{5}|\d{3})\b", text or "", flags=re.IGNORECASE)
    return sorted({f"DOC_{number}" for number in found})


def supported_document_ids_from_analysis(text):
    """Extract only article IDs explicitly classified as DIRECT or PARTIAL."""
    return list(evidence_classifications_from_analysis(text))


def evidence_classifications_from_analysis(text):
    """Map classified IDs to usable evidence levels, dropping contradictory partials."""
    accepted = {}
    rejected = set()
    for line in (text or "").splitlines():
        # Ollama sometimes wraps the status in Markdown emphasis or table
        # delimiters. Normalize presentation only; still require a canonical
        # document ID and an explicit classification on the same line.
        normalized = re.sub(r"[*`_]+", "", line)
        id_match = re.search(r"\b(DOC[_ -]?\d{5}|DOC[_ -]?\d{3})\b", normalized, flags=re.IGNORECASE)
        if not id_match:
            continue
        label_match = re.search(r"\b(DIRECT|PARTIAL|IRRELEVANT)\b", normalized, flags=re.IGNORECASE)
        if not label_match:
            continue
        document_id = cited_document_ids(id_match.group(1))
        if not document_id:
            continue
        document_id = document_id[0]
        if document_id in rejected:
            continue
        label = label_match.group(1).upper()
        if label in {"DIRECT", "PARTIAL"}:
            accepted[document_id] = label.casefold()
        else:
            # A repeated contradictory line may never upgrade IRRELEVANT
            # evidence to usable evidence.
            accepted.pop(document_id, None)
            rejected.add(document_id)
    return accepted
