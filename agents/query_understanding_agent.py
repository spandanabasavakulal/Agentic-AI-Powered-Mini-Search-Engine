from agents.ollama_client import OllamaClient
from agents.diagnostics import safe_error_message
from search_engine.preprocessing import preprocess_text
from search_engine.query_expansion import meaningful_expansion
from search_engine.query_context import query_context


class QueryUnderstandingAgent:
    def __init__(self, client=None):
        self.client = client or OllamaClient()
        self.last_error = ""

    def understand_query(self, user_query):
        if not isinstance(user_query, str):
            raise TypeError("query must be a string")
        if not user_query.strip():
            self.last_error = ""
            return {
                "original_query": user_query,
                "intent": "No search query provided",
                "topic": "",
                "keywords": [],
                "expanded_query": "",
                "model_expansion": "",
                "query_context": query_context(user_query),
                "used_fallback": False,
                "empty_query": True,
            }
        prompt = f'''Analyze this news search query and return JSON with string fields "intent", "topic", "requested_information", "expanded_query", and arrays "keywords", "entities", and "constraints". Distinguish informational, analytical, comparative, and investigative tasks. Extract only entities present in the query. Suggest only direct synonyms; do not add related events, organizations, or broader topics. Do not answer the query.\nQuery: {user_query}'''
        aliases = meaningful_expansion(user_query)
        safe_expansion = " ".join([user_query, *aliases])
        context = query_context(user_query)
        try:
            parsed = self.client.generate(prompt, json_mode=True)
            if not isinstance(parsed, dict):
                raise ValueError("Expected a JSON object")
            self.last_error = ""
            keywords = parsed.get("keywords", [])
            if not isinstance(keywords, list):
                keywords = []
            entities = parsed.get("entities", [])
            if not isinstance(entities, list):
                entities = []
            return {
                "original_query": user_query,
                # The model's interpretation remains visible, while the exposed
                # intent is normalized from the query form to prevent drift.
                "intent": context["intent"],
                "model_intent": str(parsed.get("intent", "")),
                "topic": context["main_topic"],
                "model_topic": str(parsed.get("topic", "")),
                "entities": [str(entity).strip() for entity in entities if str(entity).strip()],
                "requested_information": context["requested_information"],
                "constraints": context["constraints"],
                "keywords": list(dict.fromkeys(preprocess_text(user_query) + [word.lower() for word in aliases])),
                # Free-form LLM expansions can drift. Keep for transparency, but do not feed it to retrieval.
                "expanded_query": safe_expansion,
                "model_expansion": str(parsed.get("expanded_query", "")).strip(),
                "query_context": context,
                "used_fallback": False,
            }
        except Exception as error:
            # Retrieval remains available when the selected provider fails or returns invalid JSON.
            self.last_error = safe_error_message(error)
            words = list(dict.fromkeys(preprocess_text(user_query) + [word.lower() for word in aliases]))
            return {
                "original_query": user_query,
                "intent": context["intent"],
                "model_intent": "",
                "topic": context["main_topic"],
                "entities": context["entities"],
                "requested_information": context["requested_information"],
                "constraints": context["constraints"],
                "keywords": words,
                "expanded_query": safe_expansion,
                "used_fallback": True,
                "fallback_error": self.last_error,
                "query_context": context,
            }
