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
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> str | None:
        if not self._client:
            return None
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = self._client.chat.completions.create(**kwargs)
            choice = response.choices[0]
            if choice.finish_reason == "length":
                logger.warning(
                    "LLM response truncated (finish_reason=length, max_tokens=%d).", max_tokens
                )
            content = choice.message.content
            return content.strip() if content else None
        except Exception as exc:
            # Some OpenAI-compatible providers/models reject response_format; retry once without it
            if json_mode:
                kwargs.pop("response_format", None)
                try:
                    response = self._client.chat.completions.create(**kwargs)
                    choice = response.choices[0]
                    if choice.finish_reason == "length":
                        logger.warning(
                            "LLM response truncated (finish_reason=length, max_tokens=%d).",
                            max_tokens,
                        )
                    content = choice.message.content
                    return content.strip() if content else None
                except Exception as retry_exc:
                    logger.warning("LLM completion failed, falling back to local mode: %s", retry_exc)
                    return None
            logger.warning("LLM completion failed, falling back to local mode: %s", exc)
            return None

    @staticmethod
    def _extract_json_object(raw: str) -> dict[str, Any] | None:
        """Parse a JSON object even if wrapped in <think> tags, prose, or markdown fences."""
        import re

        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
        # Strip markdown fences anywhere in the string
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

        # Fallback: scan for the first valid JSON object in the text
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", cleaned):
            try:
                parsed, _ = decoder.raw_decode(cleaned[match.start() :])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
        return None

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> dict[str, Any] | None:
        raw = self.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        if not raw:
            return None
        parsed = self._extract_json_object(raw)
        if parsed is None:
            logger.warning("Failed to parse JSON from LLM response (len=%d): %s", len(raw), raw[:400])
        return parsed
