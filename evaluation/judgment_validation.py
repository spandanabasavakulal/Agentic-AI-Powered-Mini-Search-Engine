"""Validate manually maintained judgment IDs against the active corpus."""


def invalid_relevance_judgments(judgments, document_ids):
    valid_ids = {str(document_id) for document_id in document_ids}
    return {
        query: [str(document_id) for document_id in judged_ids if str(document_id) not in valid_ids]
        for query, judged_ids in judgments.items()
        if any(str(document_id) not in valid_ids for document_id in judged_ids)
    }


def require_valid_relevance_judgments(judgments, document_ids):
    invalid = invalid_relevance_judgments(judgments, document_ids)
    if invalid:
        details = "; ".join(
            f"{query!r}: {', '.join(document_ids)}"
            for query, document_ids in invalid.items()
        )
        raise ValueError(
            "Cannot calculate retrieval metrics: relevance judgments reference IDs absent from the active "
            f"dataset. Review and re-judge these manually; labels were not changed. {details}"
        )
    return True
