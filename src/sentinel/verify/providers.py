"""Provider clients for Tier 2. HTTP connections are reused per provider.

Model names and keys come from environment variables named in the config. No
model identifier or secret is stored in code. Error messages never include
keys or full URLs.
"""

from __future__ import annotations

import base64
import contextlib
import http.client
import json
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlsplit

from sentinel.config import VerifyConfig


class ProviderError(RuntimeError):
    """Base provider failure. The message never contains a secret."""


class ProviderTimeout(ProviderError):
    """The provider did not answer in time."""


class ProviderRateLimited(ProviderError):
    """The provider returned HTTP 429."""


class ProviderHttpError(ProviderError):
    """The provider returned another HTTP error status."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class PromptRequest:
    prompt_text: str
    image_png: bytes
    crop_hash: str
    prompt_sha256: str = ""
    repair_note: str | None = None

    def full_text(self) -> str:
        if self.repair_note:
            return f"{self.prompt_text}\n\n{self.repair_note}"
        return self.prompt_text


class ProviderClient(ABC):
    """One verifier provider. ``complete`` returns raw reply text."""

    name: str
    model: str
    timeout_s: float
    rpm: int

    @abstractmethod
    def complete(self, request: PromptRequest) -> str:
        """Send one prompt and crop. Raise ProviderError subclasses on failure."""

    def ping_text(self) -> str:
        """Send one minimal text-only call (no image). Used by provider-check."""
        raise ProviderError(f"{self.name}: text-only check is not supported")

    def list_models(self) -> list[str]:
        """Return model IDs the provider lists for this key/host."""
        raise ProviderError(f"{self.name}: listing models is not supported")

    def warm(self) -> None:  # noqa: B027  # pragma: no cover - optional
        """Warm the provider (Ollama keeps the model loaded)."""

    def close(self) -> None:  # noqa: B027  # pragma: no cover - optional
        """Release the connection."""


class _HttpClient(ProviderClient):
    """Persistent HTTP/HTTPS connection with one request per call."""

    scheme = "https"
    default_port: int | None = None

    def __init__(
        self,
        *,
        name: str,
        model: str,
        timeout_s: float,
        rpm: int,
        host: str,
        port: int | None = None,
        base_path: str = "",
    ) -> None:
        self.name = name
        self.model = model
        self.timeout_s = timeout_s
        self.rpm = rpm
        self._host = host
        self._port = port if port is not None else self.default_port
        self._base_path = base_path.rstrip("/")
        self._conn: http.client.HTTPConnection | None = None

    def _connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self.scheme == "https":
                self._conn = http.client.HTTPSConnection(
                    self._host, self._port, timeout=self.timeout_s
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self._host, self._port, timeout=self.timeout_s
                )
        return self._conn

    def _drop_connection(self) -> None:
        if self._conn is not None:
            with contextlib.suppress(OSError):
                self._conn.close()
            self._conn = None

    def _post(
        self, path: str, headers: Mapping[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        request_headers = {"Content-Type": "application/json", **headers}
        conn = self._connection()
        try:
            conn.request("POST", f"{self._base_path}{path}", body=body, headers=request_headers)
            response = conn.getresponse()
            raw = response.read()
            status = response.status
        except TimeoutError as exc:
            self._drop_connection()
            raise ProviderTimeout(f"{self.name}: timeout after {self.timeout_s:.1f}s") from exc
        except (OSError, http.client.HTTPException) as exc:
            self._drop_connection()
            raise ProviderError(f"{self.name}: connection error") from exc
        if status == 429:
            self._drop_connection()
            raise ProviderRateLimited(f"{self.name}: HTTP 429")
        if status >= 400:
            raise ProviderHttpError(f"{self.name}: HTTP {status}", status_code=status)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(f"{self.name}: reply is not JSON") from exc
        if not isinstance(data, dict):
            raise ProviderError(f"{self.name}: reply is not a JSON object")
        return data

    def _get(self, path: str, headers: Mapping[str, str]) -> dict[str, Any]:
        conn = self._connection()
        try:
            conn.request("GET", f"{self._base_path}{path}", headers=dict(headers))
            response = conn.getresponse()
            raw = response.read()
            status = response.status
        except TimeoutError as exc:
            self._drop_connection()
            raise ProviderTimeout(f"{self.name}: timeout after {self.timeout_s:.1f}s") from exc
        except (OSError, http.client.HTTPException) as exc:
            self._drop_connection()
            raise ProviderError(f"{self.name}: connection error") from exc
        if status == 429:
            self._drop_connection()
            raise ProviderRateLimited(f"{self.name}: HTTP 429")
        if status >= 400:
            raise ProviderHttpError(f"{self.name}: HTTP {status}", status_code=status)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(f"{self.name}: reply is not JSON") from exc
        if not isinstance(data, dict):
            raise ProviderError(f"{self.name}: reply is not a JSON object")
        return data

    def close(self) -> None:
        self._drop_connection()


def _b64(image_png: bytes) -> str:
    return base64.b64encode(image_png).decode("ascii")


class GroqClient(_HttpClient):
    """Groq OpenAI-compatible chat completions."""

    scheme = "https"
    HOST = "api.groq.com"

    def __init__(self, *, name: str, model: str, api_key: str, timeout_s: float, rpm: int) -> None:
        super().__init__(name=name, model=model, timeout_s=timeout_s, rpm=rpm, host=self.HOST)
        self._api_key = api_key

    def complete(self, request: PromptRequest) -> str:
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 120,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": request.full_text()},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{_b64(request.image_png)}"
                            },
                        },
                    ],
                }
            ],
        }
        data = self._post(
            "/openai/v1/chat/completions",
            {"Authorization": f"Bearer {self._api_key}"},
            payload,
        )
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name}: reply has no message content") from exc

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def ping_text(self) -> str:
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 5,
            "messages": [{"role": "user", "content": "Reply with OK."}],
        }
        data = self._post("/openai/v1/chat/completions", self._auth_headers(), payload)
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name}: reply has no message content") from exc

    def list_models(self) -> list[str]:
        data = self._get("/openai/v1/models", self._auth_headers())
        items = data.get("data", [])
        if not isinstance(items, list):
            raise ProviderError(f"{self.name}: model list has an unexpected shape")
        return sorted(str(item["id"]) for item in items if isinstance(item, dict) and "id" in item)


class GeminiClient(_HttpClient):
    """Google Gemini generateContent with an inline PNG crop."""

    scheme = "https"
    HOST = "generativelanguage.googleapis.com"

    def __init__(self, *, name: str, model: str, api_key: str, timeout_s: float, rpm: int) -> None:
        super().__init__(name=name, model=model, timeout_s=timeout_s, rpm=rpm, host=self.HOST)
        self._api_key = api_key

    def complete(self, request: PromptRequest) -> str:
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": request.full_text()},
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": _b64(request.image_png),
                            }
                        },
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 120,
                "responseMimeType": "application/json",
            },
        }
        model = quote(self.model, safe="")
        key = quote(self._api_key, safe="")
        path = f"/v1beta/models/{model}:generateContent?key={key}"
        data = self._post(path, {}, payload)
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(str(part.get("text", "")) for part in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name}: reply has no text part") from exc
        if not text.strip():
            raise ProviderError(f"{self.name}: reply text is empty")
        return text

    def ping_text(self) -> str:
        payload = {
            "contents": [{"role": "user", "parts": [{"text": "Reply with OK."}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 5},
        }
        model = quote(self.model, safe="")
        key = quote(self._api_key, safe="")
        data = self._post(f"/v1beta/models/{model}:generateContent?key={key}", {}, payload)
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(str(part.get("text", "")) for part in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.name}: reply has no text part") from exc
        if not text.strip():
            raise ProviderError(f"{self.name}: reply text is empty")
        return text

    def list_models(self) -> list[str]:
        key = quote(self._api_key, safe="")
        data = self._get(f"/v1beta/models?key={key}", {})
        items = data.get("models", [])
        if not isinstance(items, list):
            raise ProviderError(f"{self.name}: model list has an unexpected shape")
        names: list[str] = []
        for item in items:
            if not isinstance(item, dict) or "name" not in item:
                continue
            name = str(item["name"])
            names.append(name[len("models/") :] if name.startswith("models/") else name)
        return sorted(names)


class OllamaClient(_HttpClient):
    """Local Ollama chat endpoint. Keeps the model loaded with keep_alive."""

    scheme = "http"

    def __init__(
        self,
        *,
        name: str,
        model: str,
        timeout_s: float,
        rpm: int,
        host: str,
        keep_alive: str,
    ) -> None:
        parts = urlsplit(host if "://" in host else f"http://{host}")
        scheme = parts.scheme or "http"
        parsed_host = parts.hostname or "127.0.0.1"
        port = parts.port or (443 if scheme == "https" else 11434 if scheme == "http" else 80)
        super().__init__(
            name=name,
            model=model,
            timeout_s=timeout_s,
            rpm=rpm,
            host=parsed_host,
            port=port,
            base_path=parts.path or "",
        )
        self.scheme = scheme
        self.keep_alive = keep_alive

    def complete(self, request: PromptRequest) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": self.keep_alive,
            "messages": [
                {
                    "role": "user",
                    "content": request.full_text(),
                    "images": [_b64(request.image_png)],
                }
            ],
            "options": {"temperature": 0, "num_predict": 120},
        }
        data = self._post("/api/chat", {}, payload)
        try:
            return str(data["message"]["content"])
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"{self.name}: reply has no message content") from exc

    def warm(self) -> None:
        payload = {"model": self.model, "keep_alive": self.keep_alive}
        self._post("/api/generate", {}, payload)

    def ping_text(self) -> str:
        payload = {
            "model": self.model,
            "prompt": "Reply with OK.",
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0, "num_predict": 5},
        }
        data = self._post("/api/generate", {}, payload)
        try:
            return str(data["response"])
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"{self.name}: reply has no response text") from exc

    def list_models(self) -> list[str]:
        data = self._get("/api/tags", {})
        items = data.get("models", [])
        if not isinstance(items, list):
            raise ProviderError(f"{self.name}: model list has an unexpected shape")
        return sorted(
            str(item["name"]) for item in items if isinstance(item, dict) and "name" in item
        )


class ClaudeClient(_HttpClient):
    """Anthropic Messages API (optional provider)."""

    scheme = "https"
    HOST = "api.anthropic.com"

    def __init__(self, *, name: str, model: str, api_key: str, timeout_s: float, rpm: int) -> None:
        super().__init__(name=name, model=model, timeout_s=timeout_s, rpm=rpm, host=self.HOST)
        self._api_key = api_key

    def complete(self, request: PromptRequest) -> str:
        payload = {
            "model": self.model,
            "max_tokens": 120,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": _b64(request.image_png),
                            },
                        },
                        {"type": "text", "text": request.full_text()},
                    ],
                }
            ],
        }
        data = self._post(
            "/v1/messages",
            {"x-api-key": self._api_key, "anthropic-version": "2023-06-01"},
            payload,
        )
        try:
            parts = data["content"]
            text = "".join(
                str(part.get("text", "")) for part in parts if part.get("type") == "text"
            )
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"{self.name}: reply has no text part") from exc
        if not text.strip():
            raise ProviderError(f"{self.name}: reply text is empty")
        return text

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self._api_key, "anthropic-version": "2023-06-01"}

    def ping_text(self) -> str:
        payload = {
            "model": self.model,
            "max_tokens": 5,
            "temperature": 0,
            "messages": [{"role": "user", "content": "Reply with OK."}],
        }
        data = self._post("/v1/messages", self._headers(), payload)
        try:
            parts = data["content"]
            text = "".join(
                str(part.get("text", "")) for part in parts if part.get("type") == "text"
            )
        except (KeyError, TypeError) as exc:
            raise ProviderError(f"{self.name}: reply has no text part") from exc
        if not text.strip():
            raise ProviderError(f"{self.name}: reply text is empty")
        return text

    def list_models(self) -> list[str]:
        data = self._get("/v1/models", self._headers())
        items = data.get("data", [])
        if not isinstance(items, list):
            raise ProviderError(f"{self.name}: model list has an unexpected shape")
        return sorted(str(item["id"]) for item in items if isinstance(item, dict) and "id" in item)


def build_provider_clients(
    verify: VerifyConfig, environ: Mapping[str, str] | None = None
) -> tuple[list[ProviderClient], list[dict[str, str]]]:
    """Build clients for configured providers whose model env and key are set.

    Returns ``(clients, skipped)`` where ``skipped`` lists provider names and
    the reason they were not built. No secret is included in the reason.
    """
    env = os.environ if environ is None else environ
    clients: list[ProviderClient] = []
    skipped: list[dict[str, str]] = []
    for provider in verify.providers:
        model = (env.get(provider.model_env) or "").strip()
        if not model:
            skipped.append(
                {"name": provider.name, "reason": f"model env {provider.model_env} is not set"}
            )
            continue
        if provider.name == "ollama":
            host_env = provider.host_env or "OLLAMA_HOST"
            host = (env.get(host_env) or "http://127.0.0.1:11434").strip()
            clients.append(
                OllamaClient(
                    name=provider.name,
                    model=model,
                    timeout_s=provider.timeout_s,
                    rpm=provider.rpm,
                    host=host,
                    keep_alive=provider.keep_alive or "30m",
                )
            )
            continue
        key_env = provider.api_key_env or ""
        api_key = (env.get(key_env) or "").strip()
        if not api_key:
            skipped.append({"name": provider.name, "reason": f"api key env {key_env} is not set"})
            continue
        if provider.name == "groq":
            clients.append(
                GroqClient(
                    name=provider.name,
                    model=model,
                    api_key=api_key,
                    timeout_s=provider.timeout_s,
                    rpm=provider.rpm,
                )
            )
        elif provider.name == "gemini":
            clients.append(
                GeminiClient(
                    name=provider.name,
                    model=model,
                    api_key=api_key,
                    timeout_s=provider.timeout_s,
                    rpm=provider.rpm,
                )
            )
        elif provider.name == "claude":
            clients.append(
                ClaudeClient(
                    name=provider.name,
                    model=model,
                    api_key=api_key,
                    timeout_s=provider.timeout_s,
                    rpm=provider.rpm,
                )
            )
        else:  # pragma: no cover - config validation keeps names closed
            skipped.append({"name": provider.name, "reason": "no client for this provider"})
    return clients, skipped


__all__ = [
    "ClaudeClient",
    "GeminiClient",
    "GroqClient",
    "OllamaClient",
    "PromptRequest",
    "ProviderClient",
    "ProviderError",
    "ProviderHttpError",
    "ProviderRateLimited",
    "ProviderTimeout",
    "build_provider_clients",
]
