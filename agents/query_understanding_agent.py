
import requests
import json


class QueryUnderstandingAgent:

    def __init__(self, model="llama3.2:latest"):
        self.model = model
        self.api_url = "http://localhost:11434/api/chat"

    def understand_query(self, user_query):

        prompt = f"""
        You are a Query Understanding Agent for a news search engine.

        Analyze the user's search query and return:
        1. intent: The user's search intention.
        2. topic: The main subject.
        3. keywords: A list of important search keywords.
        4. expanded_query: A broader search query using relevant terms.

        Return only valid JSON in this format:
        {{
            "intent": "string",
            "topic": "string",
            "keywords": ["word1", "word2"],
            "expanded_query": "string"
        }}

        User query: {user_query}
        """

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.1
            }
        }

        try:
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=120
            )

            response.raise_for_status()

            result = response.json()
            content = result["message"]["content"]

            parsed_result = json.loads(content)

            return {
                "original_query": user_query,
                "intent": parsed_result["intent"],
                "topic": parsed_result["topic"],
                "keywords": parsed_result["keywords"],
                "expanded_query": parsed_result["expanded_query"]
            }

        except requests.exceptions.RequestException as error:
            print("Ollama connection error:", error)
            return None

        except (KeyError, ValueError, TypeError) as error:
            print("Invalid model response:", error)
            return None


if __name__ == "__main__":

    agent = QueryUnderstandingAgent()

    query = "Find news about artificial intelligence in healthcare"

    result = agent.understand_query(query)

    print("\nQUERY UNDERSTANDING AGENT OUTPUT")

    if result:
        print(json.dumps(result, indent=4))
