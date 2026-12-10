"""Small shared client for the local Ollama chat API."""
import json

import requests


class OllamaClient:
    def __init__(self, model="llama3.2:latest", base_url="http://localhost:11434", timeout=120):
        self.model = model
        self.chat_url = f"{base_url.rstrip('/')}/api/chat"
        self.timeout = timeout

    def generate(self, prompt, *, json_mode=False, json_schema=None, max_tokens=None):
        options = {"temperature": 0.1}
        if max_tokens is not None:
            options["num_predict"] = int(max_tokens)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": options,
        }
        if json_schema is not None:
            payload["format"] = json_schema
        elif json_mode:
            payload["format"] = "json"
        response = requests.post(self.chat_url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        content = response.json()["message"]["content"]
        return json.loads(content) if json_mode else content.strip()
