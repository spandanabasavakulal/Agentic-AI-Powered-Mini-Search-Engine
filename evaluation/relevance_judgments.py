"""Content-verified judgments for the active 10K corpus.

Only the soccer query currently has a complete, confidently crosswalked set.
Other entries below are confirmed article crosswalks but incomplete query pools;
they are excluded from metrics. See the legacy file and crosswalk CSV for
unresolved records and the unchanged original labels.
"""

RELEVANCE_JUDGMENTS = {
    "stock market economy": ["DOC_09627"],
    "computer software": ["DOC_08941"],
    "government international news": ["DOC_08330", "DOC_09929", "DOC_01017", "DOC_01897"],
    # These are confirmed duplicate/same-story coverage from the old corpus.
    "soccer": ["DOC_01002", "DOC_06536"],
}

COMPLETE_JUDGMENT_QUERIES = {"soccer"}
