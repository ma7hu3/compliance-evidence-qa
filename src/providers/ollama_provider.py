"""Local open-weight backend via Ollama.
Citations are prompt-and-parse only.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request

from src.prompts import (
    NOT_FOUND,
    build_user_prompt,
    is_abstention,
    parse_citations,
    system_prompt,
)
from src.providers.base import (
    Answer,
    Citation,
    Timer,
    cache_key,
    cache_load,
    cache_save,
    source_labels,
)
from src.retrieval import Retrieved
from src.usage import ZERO, Usage, log

logger = logging.getLogger(__name__)

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "llama3.1:8b"
TIMEOUT_S = 180 
# Thinking models (qwen3) spend part of this before the answer starts.
MAX_TOKENS = 4096
THINK: bool | None = None

class OllamaProvider:
    name = "ollama"
    cite_mode = "prompt"

    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        use_cache: bool = True,
        temperature: float = 0.0,
    ):
        # Read here rather than at import, so a .env loaded by the caller after
        # this module is imported is still picked up.
        self.model = model or os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)
        self.host = (host or os.environ.get("OLLAMA_HOST", DEFAULT_HOST)).rstrip("/")
        self.use_cache = use_cache
        self.temperature = temperature

    def _chat(self, user_text: str) -> dict:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt(self.cite_mode)},
                {"role": "user", "content": user_text},
            ],
            # Greedy decoding. An eval that cannot be re-run to the same
            # numbers is not an eval.
            "options": {
                "temperature": self.temperature,
                "num_predict": MAX_TOKENS,
            },
        }
        if THINK is not None:
            payload["think"] = THINK
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                return json.loads(resp.read())
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Could not reach Ollama at {self.host}. Is it running "
                f"('ollama serve') and is {self.model} pulled "
                f"('ollama pull {self.model}')? ({e})"
            ) from e

    def answer(self, question: str, retrieved: list[Retrieved]) -> Answer:
        key = cache_key(self.name, self.model, self.cite_mode, question, retrieved)
        if self.use_cache:
            hit = cache_load(key, retrieved)
            if hit is not None:
                log(hit.usage, question, len(retrieved), hit.abstained)
                return hit

        if not retrieved:
            # Logged like any other run, with source="skipped", so the usage log can
            # tell "nothing to answer from" apart from a cache hit. Both are free.
            log(ZERO, question, 0, True)
            return Answer(NOT_FOUND, [], True, ZERO, self.cite_mode)

        user_text = build_user_prompt(
            question, [r.text for r in retrieved], source_labels(retrieved)
        )

        with Timer() as t:
            resp = self._chat(user_text)

        # A cut-off answer can lose its closing [n] markers, which would read as
        # an uncited answer rather than a truncated one.
        truncated = resp.get("done_reason") == "length"
        if truncated:
            logger.warning(
                "Answer hit num_predict (%d) and may be cut off; not caching it.",
                MAX_TOKENS,
            )

        text = (resp.get("message") or {}).get("content", "").strip()
        idxs = parse_citations(text, len(retrieved))
        cites = [Citation(chunk=retrieved[i].chunk) for i in idxs]

        abstained = is_abstention(text)
        if abstained:
            cites = []

        usage = Usage(
            provider=self.name,
            model=self.model,
            input_tokens=resp.get("prompt_eval_count", 0),
            output_tokens=resp.get("eval_count", 0),
            cost_usd=0.0,  # local weights, no per-token cost
            latency_s=round(t.seconds, 3),
            # "api" means a model was actually called, not that money was spent.
            # Filter by provider in summarise() before quoting a billed figure.
            source="api",
        )

        ans = Answer(text, cites, abstained, usage, self.cite_mode)
        # Caching a truncated answer would pay once and be wrong every time after.
        if self.use_cache and not truncated:
            cache_save(key, ans, retrieved)
        log(usage, question, len(retrieved), abstained)
        return ans