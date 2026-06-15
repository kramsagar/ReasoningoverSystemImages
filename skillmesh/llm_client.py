"""
llm_client.py -- pluggable LLM client for SkillMesh.

LocalLLMClient talks to ANY OpenAI-compatible /v1/chat/completions endpoint
running on your machine -- Ollama, LM Studio, llama.cpp server, vLLM, or a
local bridge of your own. Configure the endpoint in config.py / env vars.

Vision requests use the standard OpenAI "image_url" content part with a
base64 data URI -- supported by Ollama (llava, llama3.2-vision, bakllava,
...), LM Studio, and most other OpenAI-compatible servers.

Why not call GitHub Copilot's vscode.lm directly?
    vscode.lm is a JS/TS API only available inside a running VS Code
    extension -- there is no way to call it from a plain Python process.
    If you build a small bridge extension that re-exposes it as an
    OpenAI-compatible HTTP endpoint, just set SKILLMESH_LLM_URL to that
    bridge's address; nothing else here needs to change.
"""

from __future__ import annotations

import base64
import mimetypes
from typing import List, Optional

import requests


class LLMError(RuntimeError):
    """Raised when the local LLM endpoint is unreachable or returns an error."""


class LocalLLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        chat_model: str,
        vision_model: str,
        timeout: int = 300,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.chat_model = chat_model
        self.vision_model = vision_model
        self.timeout = timeout

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def chat(
        self,
        messages: List[dict],
        system: Optional[str] = None,
        temperature: float = 0.2,
        model: Optional[str] = None,
    ) -> str:
        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        payload = {
            "model": model or self.chat_model,
            "messages": full_messages,
            "temperature": temperature,
        }
        return self._post(payload)

    def vision(
        self,
        image_path: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.1,
        model: Optional[str] = None,
    ) -> str:
        mime = mimetypes.guess_type(image_path)[0] or "image/png"
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        data_uri = f"data:{mime};base64,{b64}"

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        )

        payload = {
            "model": model or self.vision_model,
            "messages": messages,
            "temperature": temperature,
        }
        return self._post(payload)

    def _post(self, payload: dict) -> str:
        url = f"{self.base_url}/chat/completions"
        try:
            r = requests.post(url, json=payload, headers=self._headers(), timeout=self.timeout)
        except requests.RequestException as e:
            raise LLMError(
                f"Could not reach local LLM endpoint at {url}.\n"
                f"Is your local model server running (e.g. `ollama serve`)?\n"
                f"Underlying error: {e}"
            ) from e

        if r.status_code != 200:
            raise LLMError(f"LLM endpoint returned HTTP {r.status_code}: {r.text}")

        data = r.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"Unexpected LLM response shape: {data}") from e


def build_llm_client(config: dict) -> LocalLLMClient:
    cfg = config["llm"]
    return LocalLLMClient(
        base_url=cfg["base_url"],
        api_key=cfg["api_key"],
        chat_model=cfg["chat_model"],
        vision_model=cfg["vision_model"],
        timeout=cfg.get("timeout", 300),
    )
