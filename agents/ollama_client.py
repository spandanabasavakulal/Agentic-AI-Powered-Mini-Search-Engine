"""Shared chat interface with Ollama as the backward-compatible default."""
import json
import os
import re

import requests
from agents.provider_config import get_gemini_api_key, get_provider


def _parse_model_json(content):
    """Parse JSON, escaping only invalid backslash escapes from verbatim source text."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        # Article text occasionally contains literal sequences such as ``\\a``.
        # Repair only backslashes that cannot begin a JSON escape; all decoded
        # claims still face the answer agent's exact-source and citation checks.
        repaired = re.sub(r'\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})', r"\\\\", content)
        if repaired == content:
            raise
        return json.loads(repaired)


class GeminiClient:
    """Google Gen AI chat implementation matching the shared generate API."""

    def __init__(self, model=None, timeout=120):
        self.provider = "gemini"
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.timeout = timeout
        self._api_key = get_gemini_api_key()
        self._client = None

    def generate(self, prompt, *, json_mode=False, json_schema=None, max_tokens=None):
        if not self._api_key:
            raise ValueError("Gemini is selected but GEMINI_API_KEY is missing. Add it to the environment or Streamlit Secrets.")
        if self._client is None:
            try:
                from google import genai
                from google.genai import types
            except ImportError as error:
                raise RuntimeError("Gemini support requires the google-genai dependency. Install requirements.txt.") from error
            self._client = genai.Client(api_key=self._api_key, http_options={"timeout": int(self.timeout * 1000)})
        else:
            from google.genai import types
        config = {"temperature": 0.1}
        if max_tokens is not None:
            config["max_output_tokens"] = int(max_tokens)
        if json_schema is not None:
            config.update(response_mime_type="application/json", response_json_schema=json_schema)
        elif json_mode:
            config["response_mime_type"] = "application/json"
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(**config),
        )
        content = getattr(response, "text", None)
        if not content or not content.strip():
            raise ValueError("Gemini returned an empty response.")
        return _parse_model_json(content) if json_mode else content.strip()


class OllamaClient:
    """Provider facade retained under its original name for compatibility."""

    def __init__(self, model="llama3.2:latest", base_url="http://localhost:11434", timeout=120, provider=None):
        self.provider = provider or get_provider()
        self.timeout = timeout
        if self.provider == "gemini":
            self.model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
            self.chat_url = None
            self._backend = GeminiClient(model=self.model, timeout=timeout)
            return
        self.model = model
        self.chat_url = f"{base_url.rstrip('/')}/api/chat"
        self._backend = None

    def generate(self, prompt, *, json_mode=False, json_schema=None, max_tokens=None):
        if self.provider == "gemini":
            return self._backend.generate(
                prompt,
                json_mode=json_mode,
                json_schema=json_schema,
                max_tokens=max_tokens,
            )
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
        return _parse_model_json(content) if json_mode else content.strip()
