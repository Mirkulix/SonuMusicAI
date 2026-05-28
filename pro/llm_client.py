import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests


@dataclass
class LLMConfig:
    provider: str  # "openai" | "deepseek" | "gemini"

    # OpenAI-kompatibel:
    openai_api_key: Optional[str] = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    # Gemini:
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-1.5-flash"

    @staticmethod
    def from_env() -> "LLMConfig":
        provider = (os.getenv("LLM_PROVIDER") or "openai").strip().lower()
        return LLMConfig(
            provider=provider,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_base_url=os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
            openai_model=os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            gemini_model=os.getenv("GEMINI_MODEL") or "gemini-1.5-flash",
        )


class LLMError(RuntimeError):
    pass


def _as_json(text: str) -> Any:
    """
    Robust: versucht JSON aus einem LLM-Output zu extrahieren (auch wenn Codefences drin sind).
    """
    text = text.strip()
    if "```" in text:
        # ersten JSON-Block extrahieren
        parts = text.split("```")
        # oft: ```json ... ```
        for i in range(len(parts) - 1):
            cand = parts[i + 1]
            cand = cand.replace("json", "", 1).strip()
            try:
                return json.loads(cand)
            except Exception:
                continue
    return json.loads(text)


def chat_completion(
    cfg: LLMConfig,
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.8,
    max_tokens: int = 1200,
    timeout_s: int = 60,
    # Optional Overrides (für UI)
    api_key_override: Optional[str] = None,
    base_url_override: Optional[str] = None,
    model_override: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Einheitliche Schnittstelle:
      - OpenAI/DeepSeek: /chat/completions (OpenAI kompatibel)
      - Gemini: generateContent
    """
    provider = (cfg.provider or "openai").lower()

    if provider in ("openai", "deepseek"):
        api_key = api_key_override or cfg.openai_api_key
        if not api_key:
            raise LLMError("Kein API Key gesetzt (OPENAI_API_KEY). Lege ihn in .env oder in der UI fest.")

        base_url = (base_url_override or cfg.openai_base_url).rstrip("/")
        model = model_override or cfg.openai_model

        url = f"{base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        r = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
        if r.status_code >= 400:
            raise LLMError(f"LLM API Fehler ({r.status_code}): {r.text[:2000]}")
        data = r.json()
        text = data["choices"][0]["message"]["content"]
        return text, data

    if provider == "gemini":
        api_key = api_key_override or cfg.gemini_api_key
        if not api_key:
            raise LLMError("Kein Gemini API Key gesetzt (GEMINI_API_KEY). Lege ihn in .env oder in der UI fest.")
        model = model_override or cfg.gemini_model

        # Gemini nutzt eine andere Payload-Form
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

        # Wir mappen role=system/user/assistant grob in ein text-only prompt.
        # Für bessere Qualität: System + User zusammenführen.
        sys_parts = [m["content"] for m in messages if m.get("role") == "system"]
        user_parts = [m["content"] for m in messages if m.get("role") == "user"]
        assistant_parts = [m["content"] for m in messages if m.get("role") == "assistant"]
        prompt = ""
        if sys_parts:
            prompt += "SYSTEM:\n" + "\n\n".join(sys_parts) + "\n\n"
        if assistant_parts:
            prompt += "ASSISTANT KONTEXT:\n" + "\n\n".join(assistant_parts) + "\n\n"
        prompt += "USER:\n" + "\n\n".join(user_parts)

        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": float(temperature), "maxOutputTokens": int(max_tokens)},
        }
        r = requests.post(url, json=payload, timeout=timeout_s)
        if r.status_code >= 400:
            raise LLMError(f"Gemini API Fehler ({r.status_code}): {r.text[:2000]}")
        data = r.json()
        # typischer Pfad
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return text, data

    raise LLMError(f"Unbekannter Provider: {provider}")


def json_from_llm(text: str) -> Any:
    return _as_json(text)

