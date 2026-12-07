"""Minimal Gemini REST client (requests only). The API key is read from GEMINI_API_KEY
(or an explicit opt-in env file via HP_ENV_FILE) inside this module and is never printed,
logged or written to disk."""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import requests

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class LLMError(RuntimeError):
    pass


def _load_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    source = "GEMINI_API_KEY"
    if not key:
        env_file = os.environ.get("HP_ENV_FILE")
        if env_file:
            env = Path(env_file).expanduser()
            if env.exists():
                m = re.search(r"^GEMINI_API_KEY=(.*)$", env.read_text(encoding="utf-8"), re.M)
                if m:
                    key = m.group(1).strip().strip('"').strip("'")
                    source = str(env)
    if not key:
        raise LLMError("GEMINI_API_KEY not found in environment (set GEMINI_API_KEY or HP_ENV_FILE)")
    print(f"[llm] loaded GEMINI_API_KEY from {source}", file=sys.stderr)
    return key


class Gemini:
    def __init__(self, model: str, timeout: int = 180, max_retries: int = 5):
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self._key = _load_key()

    def _scrub(self, s: str) -> str:
        return s.replace(self._key, "***") if self._key else s

    def generate_json(self, system: str, user: str, schema: dict, temperature: float, seed: int | None = None,
                      max_output_tokens: int = 8192, thinking_level: str | None = None) -> dict:
        """Returns {'text': str, 'usage': {...}, 'latency_s': float, 'attempts': int}."""
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
                "responseSchema": schema,
                "maxOutputTokens": max_output_tokens,
            },
        }
        if thinking_level:
            body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": thinking_level}
        if seed is not None:
            body["generationConfig"]["seed"] = seed
        url = API.format(model=self.model)
        last = ""
        for attempt in range(1, self.max_retries + 1):
            t0 = time.time()
            try:
                r = requests.post(url, json=body, headers={"x-goog-api-key": self._key}, timeout=self.timeout)
            except requests.RequestException as e:
                last = self._scrub(repr(e))
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code != 200:
                raise LLMError(self._scrub(f"HTTP {r.status_code}: {r.text[:300]}"))
            try:
                data = r.json()
            except ValueError as e:
                last = self._scrub(f"bad JSON in HTTP 200: {e}")
                time.sleep(min(2 ** attempt, 30))
                continue
            if not isinstance(data, dict):
                last = f"unexpected JSON root: {type(data).__name__}"
                time.sleep(min(2 ** attempt, 30))
                continue
            cands = data.get("candidates") or []
            if not isinstance(cands, list) or not cands or not isinstance(cands[0], dict) or "content" not in cands[0]:
                finish = cands[0].get("finishReason") if isinstance(cands, list) and cands and isinstance(cands[0], dict) else None
                last = f"no candidate (finish={finish})"
                continue
            content = cands[0].get("content") or {}
            parts = content.get("parts", []) if isinstance(content, dict) else []
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought"))
            u = data.get("usageMetadata") or {}
            if not isinstance(u, dict):
                u = {}
            usage = {
                "prompt_tokens": u.get("promptTokenCount", 0),
                "output_tokens": u.get("candidatesTokenCount", 0),
                "thought_tokens": u.get("thoughtsTokenCount", 0),
            }
            return {"text": text, "usage": usage, "latency_s": round(time.time() - t0, 2), "attempts": attempt,
                    "finish": cands[0].get("finishReason")}
        raise LLMError(f"gave up after {self.max_retries} attempts: {last}")

    def generate_obj(self, system: str, user: str, schema: dict, temperature: float, seed: int = 0, tries: int = 4,
                     max_output_tokens: int = 16384, thinking_level: str | None = None) -> dict:
        """generate_json + json.loads, regenerating (new seed) when the model returns malformed JSON."""
        import json

        err = ""
        for i in range(tries):
            res = self.generate_json(system, user, schema, temperature, seed=seed + i, max_output_tokens=max_output_tokens,
                                     thinking_level=thinking_level)
            try:
                return json.loads(res["text"])
            except json.JSONDecodeError as e:
                err = f"{e} (finish={res.get('finish')}, {len(res['text'])} chars)"
        raise LLMError(f"malformed JSON after {tries} tries: {err}")


def cost_usd(usage: dict, price: tuple[float, float]) -> float:
    """Output price covers candidate + thinking tokens."""
    out = usage.get("output_tokens", 0) + usage.get("thought_tokens", 0)
    return (usage.get("prompt_tokens", 0) * price[0] + out * price[1]) / 1_000_000
