"""Anthropic backend. Supports both citation mechanisms.

native  -- each retrieved chunk is sent as its own `document` block with
           citations enabled. The API returns content_block_location objects
           whose document_index points straight back at the chunk.

prompt  -- sources are numbered in plain text and the model writes [n]
           markers. Allows comparison of a hosted model against a local one without the
           citation mechanism affecting the result.
"""

from __future__ import annotations

import logging
import os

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
from src.usage import ZERO, Usage, cost_usd, log

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-haiku-4-5-20251001"
MAX_TOKENS = 1024


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        model: str | None = None,
        cite_mode: str = "native",
        use_cache: bool = True,
        api_key: str | None = None,
        # None sends no temperature: current Claude models reject the parameter.
        temperature: float | None = None,
    ):
        if cite_mode not in ("native", "prompt"):
            raise ValueError(f"cite_mode must be 'native' or 'prompt', got {cite_mode!r}")
        # Read here rather than at import, so a .env loaded by the caller after
        # this module is imported is still picked up -- the same reason the API
        # key is read lazily below.
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)
        self.cite_mode = cite_mode
        self.use_cache = use_cache
        self.temperature = temperature
        self._api_key = api_key
        self._client = None

    def _client_lazy(self):
        """Built on first use so importing this module never needs a key."""
        if self._client is None:
            from anthropic import Anthropic

            key = self._api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Put it in .env (which is "
                    "gitignored) and load it, or pass api_key=."
                )
            self._client = Anthropic(api_key=key)
        return self._client

    def _native_content(self, question: str, retrieved: list[Retrieved]) -> list[dict]:
        """One document block per chunk, so document_index maps 1:1 to a chunk.
        Title carries the filename and context carries the locator. 
        """
        blocks: list[dict] = []
        for r in retrieved:
            blocks.append(
                {
                    "type": "document",
                    "source": {
                        "type": "content",
                        "content": [{"type": "text", "text": r.text}],
                    },
                    "title": r.chunk.source_file,
                    "context": r.chunk.citation(),
                    "citations": {"enabled": True},
                }
            )
        blocks.append({"type": "text", "text": f"Question: {question}"})
        return blocks

    def _prompt_content(self, question: str, retrieved: list[Retrieved]) -> list[dict]:
        text = build_user_prompt(
            question, [r.text for r in retrieved], source_labels(retrieved)
        )
        return [{"type": "text", "text": text}]

    def _parse_native(self, content, retrieved: list[Retrieved]):
        """Collect text and one Citation per distinct document_index used."""
        text_parts: list[str] = []
        used: dict[int, str] = {}
        for block in content:
            if getattr(block, "type", None) != "text":
                continue
            text_parts.append(block.text)
            for c in getattr(block, "citations", None) or []:
                idx = getattr(c, "document_index", None)
                if idx is None or not (0 <= idx < len(retrieved)):
                    continue
                used.setdefault(idx, getattr(c, "cited_text", None))
        cites = [
            Citation(chunk=retrieved[i].chunk, quoted_text=used[i]) for i in sorted(used)
        ]
        return "".join(text_parts), cites

    def _parse_prompt(self, content, retrieved: list[Retrieved]):
        text = "".join(
            b.text for b in content if getattr(b, "type", None) == "text"
        )
        idxs = parse_citations(text, len(retrieved))
        return text, [Citation(chunk=retrieved[i].chunk) for i in idxs]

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

        content = (
            self._native_content(question, retrieved)
            if self.cite_mode == "native"
            else self._prompt_content(question, retrieved)
        )

        request = dict(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=system_prompt(self.cite_mode),
            messages=[{"role": "user", "content": content}],
        )
        if self.temperature is not None:
            request["extra_body"] = {"temperature": self.temperature}
        with Timer() as t:
            resp = self._client_lazy().messages.create(**request)

        # A cut-off answer can lose its closing [n] markers, which would read as
        # an uncited answer rather than a truncated one.
        truncated = getattr(resp, "stop_reason", None) == "max_tokens"
        if truncated:
            logger.warning(
                "Answer hit max_tokens (%d) and may be cut off; not caching it.",
                MAX_TOKENS,
            )

        if self.cite_mode == "native":
            text, cites = self._parse_native(resp.content, retrieved)
        else:
            text, cites = self._parse_prompt(resp.content, retrieved)

        in_tok = resp.usage.input_tokens
        out_tok = resp.usage.output_tokens
        usage = Usage(
            provider=self.name,
            model=self.model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost_usd(self.model, in_tok, out_tok),
            latency_s=round(t.seconds, 3),
            source="api",
        )

        abstained = is_abstention(text)
        if abstained:
            cites = []

        ans = Answer(text.strip(), cites, abstained, usage, self.cite_mode)
        # Caching a truncated answer would pay once and be wrong every time after.
        if self.use_cache and not truncated:
            cache_save(key, ans, retrieved)
        log(usage, question, len(retrieved), abstained)
        return ans