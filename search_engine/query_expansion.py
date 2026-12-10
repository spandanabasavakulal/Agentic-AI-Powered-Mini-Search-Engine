"""Conservative, deterministic aliases for common news search concepts."""
import html
import re

from search_engine.preprocessing import preprocess_text


CONCEPT_GROUPS = (
    ("artificial intelligence", "AI", "machine learning", "ML", "deep learning"),
    ("stock market", "stocks", "stock", "stock exchange", "equities", "equity market", "share market", "shares"),
)


def meaningful_expansion(query):
    """Return aliases only for recognized concepts; never use free-form LLM expansion for retrieval."""
    query_lower = query.casefold()
    aliases = []
    for group in CONCEPT_GROUPS:
        if any(re.search(r"(?<!\w)" + re.escape(alias.casefold()) + r"(?!\w)", query_lower) for alias in group):
            aliases.extend(alias for alias in group if alias.casefold() not in query_lower)
    return list(dict.fromkeys(aliases))


def concept_coverage(query, text, aliases=None):
    """Fraction of meaningful query units present in a document (phrase aware)."""
    generic_terms = {"find", "news", "article", "articles", "story", "stories", "latest", "update", "updates"}
    query_terms = [term for term in preprocess_text(query) if term not in generic_terms]
    clean_text = html.unescape(text)
    clean_text = re.sub(r"<[^>]*>", " ", clean_text)
    clean_text = re.sub(r"https?://\S+|www\.\S+", " ", clean_text, flags=re.IGNORECASE)
    document_terms = set(preprocess_text(clean_text))
    text_lower = clean_text.casefold()
    if not query_terms:
        return 0.0

    # Related expressions count as a single concept unit. This avoids treating
    # generic terms such as "intelligence" or "market" as sufficient evidence.
    query_lower = query.casefold()
    active_groups = [
        group for group in CONCEPT_GROUPS
        if any(re.search(r"(?<!\w)" + re.escape(alias.casefold()) + r"(?!\w)", query_lower) for alias in group)
    ]
    remaining_terms = set(query_terms)
    group_matches = []
    for group in active_groups:
        query_group_terms = {
            term for alias in group
            if re.search(r"(?<!\w)" + re.escape(alias.casefold()) + r"(?!\w)", query_lower)
            for term in preprocess_text(alias)
        }
        remaining_terms -= query_group_terms
        group_matches.append(any(
            re.search(r"(?<!\w)" + re.escape(alias.casefold()) + r"(?!\w)", text_lower)
            for alias in group
        ))
    units = group_matches + [term in document_terms for term in remaining_terms]
    return sum(units) / len(units) if units else 0.0
