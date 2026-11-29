"""LLM clients that stream tokens: Groq (OpenAI-compatible API) and Ollama (local Llama 3.2)."""

from __future__ import annotations

import json
from typing import Iterator

import requests

GROQ_BASE = "https://api.groq.com/openai/v1"


class LLMError(RuntimeError):
    pass


def _error_text(response: requests.Response) -> str:
    try:
        message = response.json().get("error", {})
        return message.get("message", response.text) if isinstance(message, dict) else str(message)
    except ValueError:
        return response.text[:300]


class GroqClient:
    name = "groq"

    def __init__(self, api_key: str, model: str = "llama-3.1-8b-instant",
                 base_url: str = GROQ_BASE, session: requests.Session | None = None):
        self.api_key, self.model, self.base_url = api_key, model, base_url.rstrip("/")
        self.session = session or requests.Session()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def list_models(self) -> list[str]:
        """Chat models the account can use right now (Groq retires models, so ask instead of guessing)."""
        response = self.session.get(f"{self.base_url}/models", headers=self._headers(), timeout=30)
        if not response.ok:
            raise LLMError(f"Groq model list failed ({response.status_code}): {_error_text(response)}")
        skip = ("whisper", "orpheus", "guard", "tts", "embed")
        ids = [m["id"] for m in response.json().get("data", []) if not any(s in m["id"] for s in skip)]
        return sorted(ids)

    def stream(self, messages: list[dict], temperature: float = 0.1, max_tokens: int = 800) -> Iterator[str]:
        if not self.configured:
            raise LLMError("GROQ_API_KEY is not set.")
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens, "stream": True}
        try:
            response = self.session.post(f"{self.base_url}/chat/completions", headers=self._headers(),
                                         json=payload, stream=True, timeout=120)
        except requests.ConnectionError as exc:
            raise LLMError("Can't reach the Groq API. Check your internet connection.") from exc
        if response.status_code == 401:
            raise LLMError("Groq rejected the API key (401). Check GROQ_API_KEY.")
        if response.status_code in (400, 404):
            raise LLMError(f"Groq can't use model '{self.model}': {_error_text(response)} "
                           "Pick a model from your Groq console list.")
        if response.status_code == 429:
            raise LLMError("Groq rate limit reached (429). Wait a moment and try again.")
        if not response.ok:
            raise LLMError(f"Groq error ({response.status_code}): {_error_text(response)}")
        for raw in response.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data:"):
                continue
            data = raw[5:].strip()
            if data == "[DONE]":
                break
            try:
                delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
            except (ValueError, KeyError, IndexError):
                continue
            if delta:
                yield delta


class OllamaClient:
    name = "ollama"

    def __init__(self, model: str = "llama3.2", url: str = "http://localhost:11434",
                 session: requests.Session | None = None):
        self.model, self.url = model, url.rstrip("/")
        self.session = session or requests.Session()

    @property
    def configured(self) -> bool:
        return True

    def stream(self, messages: list[dict], temperature: float = 0.1, max_tokens: int = 800) -> Iterator[str]:
        payload = {"model": self.model, "messages": messages, "stream": True,
                   "options": {"temperature": temperature, "num_predict": max_tokens}}
        try:
            response = self.session.post(f"{self.url}/api/chat", json=payload, stream=True, timeout=300)
        except requests.ConnectionError as exc:
            raise LLMError(f"Can't reach Ollama at {self.url}. Start it and run: ollama pull {self.model}") from exc
        if response.status_code == 404:
            raise LLMError(f"Ollama doesn't have '{self.model}'. Run: ollama pull {self.model}")
        if not response.ok:
            raise LLMError(f"Ollama error ({response.status_code}): {_error_text(response)}")
        for raw in response.iter_lines(decode_unicode=True):
            if not raw:
                continue
            try:
                chunk = json.loads(raw)
            except ValueError:
                continue
            content = chunk.get("message", {}).get("content")
            if content:
                yield content
            if chunk.get("done"):
                break
