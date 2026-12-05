"""Pick a backend by name.

Create a swappable model layer.
"""

from __future__ import annotations

import os

from src.providers.base import Answer, Citation, Provider

__all__ = ["PROVIDERS", "Answer", "Citation", "Provider", "get_provider"]

PROVIDERS = ("anthropic", "ollama")
DEFAULT_PROVIDER = "ollama"
DEFAULT_CITE_MODE = "native"

def get_provider(
    name: str = "ollama",
    model: str | None = None,
    cite_mode: str | None = None,
    use_cache: bool = True,
    cache_sources: bool = False,
) -> Provider:
    name = (name or os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER)).lower()

    if name == "anthropic":
        from src.providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            model=model,
            cite_mode=cite_mode or os.environ.get("CITE_MODE", DEFAULT_CITE_MODE),
            use_cache=use_cache,
            cache_sources=cache_sources,
        )

    if cache_sources:
        raise ValueError("cache_sources is supported by the anthropic provider only")

    if name == "ollama":
        from src.providers.ollama_provider import OllamaProvider

        if cite_mode not in (None, "prompt"):
            raise ValueError("ollama supports cite_mode='prompt' only")
        return OllamaProvider(model=model, use_cache=use_cache)

    raise ValueError(f"Unknown provider {name!r}. Options: {', '.join(PROVIDERS)}")