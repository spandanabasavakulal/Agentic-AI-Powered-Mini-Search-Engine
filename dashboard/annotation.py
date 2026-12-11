"""Beginner-friendly Streamlit interface for human relevance judgments."""
from pathlib import Path

import streamlit as st

from evaluation.annotation_workflow import load_annotations, save_query_annotations


GRADE_LABELS = {
    "": "Not reviewed",
    "0": "0 — Irrelevant",
    "1": "1 — Partially relevant",
    "2": "2 — Highly relevant",
}


def render_human_annotation(annotation_path):
    st.title("Human Relevance Annotation")
    st.caption("Read each article and judge how well it answers the benchmark query. Grades are never generated automatically.")
    path = Path(annotation_path)
    try:
        annotations = load_annotations(path)
    except (OSError, ValueError) as error:
        st.error(f"Could not load the annotation file: {error}")
        return

    completed = int(annotations["relevance_grade"].isin(["0", "1", "2"]).sum())
    total = len(annotations)
    st.progress(completed / total if total else 0.0, text=f"{completed}/{total} articles graded")
    st.caption("A query is included in retrieval metrics only after every candidate for that query has a valid grade.")

    query_rows = annotations.drop_duplicates("query_id")[["query_id", "query"]]
    labels = {
        f"{row.query_id} · {row.query}": str(row.query_id)
        for row in query_rows.itertuples(index=False)
    }
    selected_label = st.selectbox("Choose a benchmark query", list(labels))
    query_id = labels[selected_label]
    rows = annotations[annotations["query_id"] == query_id]
    query_completed = int(rows["relevance_grade"].isin(["0", "1", "2"]).sum())
    st.write(f"**Progress for this query:** {query_completed}/{len(rows)} candidates graded")
    st.info(
        "0 = Irrelevant · 1 = Partially relevant · 2 = Highly relevant. "
        "Leave ‘Not reviewed’ selected when you have not made a judgment."
    )

    widget_keys = {}
    with st.form(f"annotation_form_{query_id}"):
        for row in rows.itertuples(index=False):
            document_id = str(row.document_id)
            with st.expander(f"{document_id} · {row.category}", expanded=False):
                st.write(row.document_text)
                grade_key = f"annotation_grade_{query_id}_{document_id}"
                note_key = f"annotation_note_{query_id}_{document_id}"
                saved_grade = str(row.relevance_grade)
                if grade_key not in st.session_state:
                    st.session_state[grade_key] = saved_grade
                if note_key not in st.session_state:
                    st.session_state[note_key] = str(row.reviewer_notes)
                st.selectbox(
                    "Relevance grade",
                    options=["", "0", "1", "2"],
                    format_func=lambda value: GRADE_LABELS[value],
                    key=grade_key,
                )
                st.text_input("Reviewer note (optional)", key=note_key)
                widget_keys[document_id] = (grade_key, note_key)
        submitted = st.form_submit_button("Save grades for this query", type="primary", width="stretch")

    if submitted:
        updates = {
            document_id: {
                "relevance_grade": st.session_state[grade_key],
                "reviewer_notes": st.session_state[note_key],
            }
            for document_id, (grade_key, note_key) in widget_keys.items()
        }
        try:
            saved = save_query_annotations(path, query_id, updates)
        except (OSError, ValueError) as error:
            st.error(f"Grades were not saved: {error}")
            return
        saved_total = int(saved["relevance_grade"].isin(["0", "1", "2"]).sum())
        st.success(f"Saved this query safely. Overall progress: {saved_total}/{len(saved)} articles graded.")
        st.rerun()
