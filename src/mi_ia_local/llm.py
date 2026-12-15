"""Cliente thread-safe para modelos LLM y embeddings locales mediante Ollama."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

import httpx


class OllamaClient:
    """Interactúa con la API HTTP local de Ollama (por defecto 127.0.0.1:11434)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:7b",
        embed_model: str = "nomic-embed-text",
        timeout: float = 120.0,
        num_ctx: int = 8192,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embed_model = embed_model
        self.timeout = timeout
        self.num_ctx = num_ctx
        self._status_cache: tuple[float, dict[str, Any]] | None = None

    def status(self, use_cache: bool = False) -> dict[str, Any]:
        """Comprueba si Ollama está encendido y lista los modelos instalados."""
        now = time.monotonic()
        if use_cache and self._status_cache and (now - self._status_cache[0]) < 5.0:
            return self._status_cache[1]
        try:
            with httpx.Client(timeout=2.5) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            has_model = any(
                m == self.model or m.startswith(f"{self.model}:") for m in models
            )
            has_embed = any(
                m == self.embed_model or m.startswith(f"{self.embed_model}:")
                for m in models
            )
            result = {
                "available": True,
                "url": self.base_url,
                "models": models,
                "configured_model": self.model,
                "has_configured_model": has_model,
                "embed_model": self.embed_model,
                "has_embed_model": has_embed,
                "error": None,
            }
        except Exception as exc:
            result = {
                "available": False,
                "url": self.base_url,
                "models": [],
                "configured_model": self.model,
                "has_configured_model": False,
                "embed_model": self.embed_model,
                "has_embed_model": False,
                "error": str(exc),
            }
        self._status_cache = (now, result)
        return result

    def _build_chat_payload(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None,
        model: str | None,
        temperature: float,
        stream: bool,
    ) -> dict[str, Any]:
        payload_messages: list[dict[str, str]] = []
        if system_prompt:
            payload_messages.append({"role": "system", "content": system_prompt})
        payload_messages.extend(messages)
        return {
            "model": model or self.model,
            "messages": payload_messages,
            "stream": stream,
            "keep_alive": "30m",
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
            },
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float = 0.4,
    ) -> str:
        """Envía una conversación a Ollama y devuelve el texto de respuesta."""
        payload = self._build_chat_payload(
            messages=messages,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            stream=False,
        )
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float = 0.4,
    ) -> Iterator[str]:
        """Transmite la respuesta de Ollama token por token para baja latencia."""
        payload = self._build_chat_payload(
            messages=messages,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            stream=True,
        )
        with httpx.Client(timeout=self.timeout) as client:
            with client.stream(
                "POST", f"{self.base_url}/api/chat", json=payload
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break

    def warm_up(self) -> None:
        """Carga el modelo en memoria para que la primera respuesta no tarde tanto."""
        try:
            with httpx.Client(timeout=self.timeout) as client:
                client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model,
                        "keep_alive": "30m",
                        "options": {"num_ctx": self.num_ctx},
                    },
                )
        except httpx.HTTPError:
            pass

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        model: str,
        tools: list[dict[str, Any]],
        execute: Any,
        rounds: int = 4,
    ) -> Iterator[str]:
        """Como chat_stream, pero ejecuta las herramientas que pida el modelo."""
        history = list(messages)
        use_tools = bool(tools)
        with httpx.Client(timeout=self.timeout) as client:
            for turn in range(rounds):
                payload = self._build_chat_payload(history, system_prompt, model, 0.4, True)
                if use_tools and turn < rounds - 1:
                    payload["tools"] = tools
                content, calls, unsupported = "", [], False
                with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                    if resp.status_code == 400 and "tools" in payload:
                        unsupported = True  # este modelo no admite herramientas
                    else:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if not line:
                                continue
                            chunk = json.loads(line)
                            if chunk.get("error"):
                                raise RuntimeError(chunk["error"])
                            message = chunk.get("message", {})
                            calls += message.get("tool_calls") or []
                            if message.get("content"):
                                content += message["content"]
                                yield message["content"]
                            if chunk.get("done"):
                                break
                if unsupported:
                    use_tools = False
                    continue
                if not calls:
                    return
                history.append({"role": "assistant", "content": content, "tool_calls": calls})
                for call in calls:
                    fn = call.get("function", {})
                    result = execute(fn.get("name", ""), fn.get("arguments") or {})
                    history.append({"role": "tool", "tool_name": fn.get("name", ""), "content": result})

    def embed(self, text: str) -> list[float] | None:
        """Obtiene vector de embedding desde Ollama si el modelo de embeddings existe."""
        if not text.strip():
            return None
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.embed_model, "input": text, "keep_alive": "10m"},
                )
                if resp.status_code == 404:
                    resp = client.post(
                        f"{self.base_url}/api/embeddings",
                        json={
                            "model": self.embed_model,
                            "prompt": text,
                            "keep_alive": "10m",
                        },
                    )
                    resp.raise_for_status()
                    emb = resp.json().get("embedding")
                    return [float(x) for x in emb] if emb else None
                resp.raise_for_status()
                embeddings = resp.json().get("embeddings") or []
                if embeddings:
                    return [float(x) for x in embeddings[0]]
        except Exception:
            return None
        return None
