from __future__ import annotations

import json
import logging
from typing import Any

from openai import OpenAI

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMClient:
    """Thin OpenAI-compatible client supporting OpenAI, Gemini, OpenRouter, or Ollama.

    When LLM_API_KEY is unset, `enabled` is False and callers cleanly fall back
    to deterministic local logic so retrieval, evaluation, and UI work keyless.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client: OpenAI | None = None
        if self.settings.llm_enabled:
            self._client = OpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=30.0,
            )

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 900,
    ) -> str | None:
        if not self._client:
            return None
        try:
            response = self._client.chat.completions.create(
                model=self.settings.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content
            return content.strip() if content else None
        except Exception as exc:
            logger.warning("LLM completion failed, falling back to local mode: %s", exc)
            return None

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 400,
    ) -> dict[str, Any] | None:
        raw = self.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not raw:
            return None
        # Strip optional markdown code fences
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON from LLM response: %s", raw[:200])
            return None
