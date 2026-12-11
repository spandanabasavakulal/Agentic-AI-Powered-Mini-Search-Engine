"""Provider settings shared by chat and embedding clients."""
import os


def _secret(name):
    """Read Streamlit secrets when available, without requiring Streamlit in tests."""
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def setting(name, default=None):
    return os.getenv(name) or _secret(name) or default


def get_provider():
    provider = str(setting("LLM_PROVIDER", "ollama")).strip().lower()
    if provider not in {"ollama", "gemini"}:
        raise ValueError("LLM_PROVIDER must be either 'ollama' or 'gemini'.")
    return provider


def get_gemini_api_key():
    return setting("GEMINI_API_KEY")
