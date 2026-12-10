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
    found = re.findall(r"\bDOC[_ -]?(\d{3})\b", text or "", flags=re.IGNORECASE)
    return sorted({f"DOC_{number}" for number in found})


def supported_document_ids_from_analysis(text):
    """Extract only article IDs explicitly classified as DIRECT or PARTIAL."""
    return list(evidence_classifications_from_analysis(text))


def evidence_classifications_from_analysis(text):
    """Map classified IDs to usable evidence levels, dropping contradictory partials."""
    accepted = {}
    for line in (text or "").splitlines():
        match = re.search(
            r"\b(DOC_\d{3})\b\]?\s*[-:]\s*(DIRECT|PARTIAL|IRRELEVANT)\b",
            line,
            flags=re.IGNORECASE,
        )
        if not match:
            continue
        document_id, label = match.group(1), match.group(2).upper()
        if label in {"DIRECT", "PARTIAL"}:
            accepted[document_id] = label.casefold()
    return accepted
