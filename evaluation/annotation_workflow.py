"""Validated, atomic persistence for human relevance annotations."""
import os
import tempfile
from pathlib import Path

import pandas as pd


ANNOTATION_COLUMNS = [
    "query_id", "query", "document_id", "document_text", "category",
    "relevance_grade", "reviewer_notes",
]
VALID_GRADES = {"", "0", "1", "2"}


def load_annotations(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        raise ValueError(f"Annotation file is missing or empty: {path}")
    frame = pd.read_csv(path, keep_default_na=False, dtype=str)
    if list(frame.columns) != ANNOTATION_COLUMNS:
        raise ValueError("Annotation CSV headers do not match the required schema")
    if frame.duplicated(["query_id", "document_id"]).any():
        raise ValueError("Annotation file has duplicate query/document keys")
    invalid = ~frame["relevance_grade"].isin(VALID_GRADES)
    if invalid.any():
        raise ValueError("Grades must be blank, 0, 1, or 2")
    return frame


def save_query_annotations(path, query_id, updates):
    """Save all rows for one query while preserving their source identity/text."""
    path = Path(path)
    frame = load_annotations(path)
    query_id = str(query_id)
    query_mask = frame["query_id"] == query_id
    if not query_mask.any():
        raise ValueError(f"Unknown query_id: {query_id}")
    expected_ids = set(frame.loc[query_mask, "document_id"])
    if set(map(str, updates)) != expected_ids:
        raise ValueError("Updates must include every candidate document for the selected query")

    for document_id, values in updates.items():
        if isinstance(values, dict):
            grade = "" if values.get("relevance_grade") is None else str(values.get("relevance_grade"))
            note = str(values.get("reviewer_notes", ""))
        else:
            grade = "" if values is None else str(values)
            note = None
        if grade not in VALID_GRADES:
            raise ValueError(f"Invalid relevance grade for {document_id}: {grade}")
        row_mask = query_mask & frame["document_id"].eq(str(document_id))
        frame.loc[row_mask, "relevance_grade"] = grade
        if note is not None:
            frame.loc[row_mask, "reviewer_notes"] = note

    # Write beside the destination and atomically replace it. Static identifiers,
    # query strings, article text, and categories are never accepted from the UI.
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".tmp",
            prefix=f".{path.name}.", dir=path.parent, delete=False,
        ) as temporary:
            temp_name = temporary.name
            frame.to_csv(temporary, index=False)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temp_name, path)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)
    return frame
