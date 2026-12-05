"""Cost accounting: cache tokens and Haiku 5.5's long-prompt rate card."""

from __future__ import annotations

import pytest

from src.usage import Usage, cost_usd

HAIKU = "claude-haiku-5-5"


def test_short_prompt_unchanged():
    assert cost_usd(HAIKU, 1_000, 100) == pytest.approx((1_000 * 0.10 + 100 * 0.50) / 1e6)


def test_prompt_of_exactly_100k_uses_short_rate():
    assert cost_usd(HAIKU, 100_000, 0) == pytest.approx(100_000 * 0.10 / 1e6)


def test_cache_read_priced_at_read_rate_on_long_card():
    # 400k cached tokens read, 100 fresh, 200 out: the prompt is over 100K, so the long card applies.
    assert cost_usd(HAIKU, 100, 200, cache_read_tokens=400_000) == pytest.approx(
        (100 * 0.50 + 400_000 * 0.50 * 0.1 + 200 * 2.50) / 1e6)


def test_cache_write_priced_at_write_rate_on_long_card():
    assert cost_usd(HAIKU, 100, 200, cache_write_tokens=400_000) == pytest.approx(
        (100 * 0.50 + 400_000 * 0.50 * 1.25 + 200 * 2.50) / 1e6)


def test_old_usage_constructor_still_works():
    u = Usage("a", "m", 1, 1, 0.0, 0.0, "api")
    assert u.cache_read_tokens == 0 and u.cache_write_tokens == 0
