from types import SimpleNamespace

import anthropic
import pytest

from claude_budget.errors import UnknownModel
from claude_budget.estimate import cache_write_multiplier, has_media, heuristic_input_tokens, worst_case_usd
from claude_budget.pricing import PRICING, TokenUsage, cost_usd, message_cost, price_for, usage_from_sdk

M = 1_000_000


@pytest.mark.parametrize(
    "model, inp, out",
    [
        ("claude-fable-5-2", 8.0, 40.0),
        ("claude-opus-5-6", 4.0, 20.0),
        ("claude-opus-5-5", 4.0, 20.0),
        ("claude-sonnet-5-6", 2.0, 10.0),
        ("claude-sonnet-5-5", 2.0, 10.0),
        ("claude-haiku-4-5", 1.0, 5.0),
    ],
)
def test_list_prices(model, inp, out):
    assert cost_usd(model, TokenUsage(input_tokens=M)) == pytest.approx(inp)
    assert cost_usd(model, TokenUsage(output_tokens=M)) == pytest.approx(out)
    assert cost_usd(model, TokenUsage(input_tokens=M, output_tokens=M)) == pytest.approx(inp + out)


@pytest.mark.parametrize(
    "model, read, write5, write1h",
    [
        ("claude-fable-5-2", 0.20, 10.0, 16.0),
        ("claude-opus-5-6", 0.20, 5.0, 8.0),
        ("claude-opus-5-5", 0.20, 5.0, 8.0),
        ("claude-sonnet-5-6", 0.10, 2.5, 4.0),
        ("claude-sonnet-5-5", 0.10, 2.5, 4.0),
        ("claude-haiku-4-5", 0.10, 1.25, 2.0),
    ],
)
def test_cache_prices(model, read, write5, write1h):
    assert cost_usd(model, TokenUsage(cache_read_tokens=M)) == pytest.approx(read)
    assert cost_usd(model, TokenUsage(cache_creation_5m_tokens=M)) == pytest.approx(write5)
    assert cost_usd(model, TokenUsage(cache_creation_1h_tokens=M)) == pytest.approx(write1h)


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-4-5"])
def test_batch_is_half_of_everything(model):
    u = TokenUsage(input_tokens=12_345, cache_creation_5m_tokens=2_000, cache_creation_1h_tokens=1_000,
                   cache_read_tokens=50_000, output_tokens=7_777)
    assert cost_usd(model, u, batch=True) == pytest.approx(cost_usd(model, u) / 2)


def test_haiku_5_5_pays_more_for_a_prompt_over_100k_tokens():
    # The whole prompt counts, cache reads and writes included, and then every token has the higher price.
    at = TokenUsage(input_tokens=40_000, cache_creation_5m_tokens=10_000, cache_read_tokens=50_000, output_tokens=1_000)
    over = TokenUsage(input_tokens=40_001, cache_creation_5m_tokens=10_000, cache_read_tokens=50_000, output_tokens=1_000)
    assert cost_usd("claude-haiku-5-5", at) == pytest.approx((40_000 * 0.10 + 10_000 * 0.125 + 50_000 * 0.01 + 1_000 * 0.50) / M)
    assert cost_usd("claude-haiku-5-5", over) == pytest.approx((40_001 * 0.50 + 10_000 * 0.625 + 50_000 * 0.05 + 1_000 * 2.50) / M)


def test_haiku_5_5_estimate_uses_the_higher_price_before_the_limit():
    assert worst_case_usd("claude-haiku-5-5", 60_000, 1_000) == pytest.approx((60_000 * 0.10 + 1_000 * 0.50) / M)
    assert worst_case_usd("claude-haiku-5-5", 80_000, 1_000) == pytest.approx((80_000 * 0.50 + 1_000 * 2.50) / M)


def test_estimate_with_default_fallbacks_covers_the_dearest_permitted_model():
    alone = worst_case_usd("claude-opus-5-6", 1_000, 500)
    both = worst_case_usd("claude-opus-5-6", 1_000, 500, fallbacks="default")
    assert both - alone == pytest.approx((1_500 * 5 + 500 * 25) / M)
    assert worst_case_usd("claude-haiku-5-5", 1_000, 500, fallbacks="default") == worst_case_usd("claude-haiku-5-5", 1_000, 500)


def test_mixed_usage_opus_by_hand():
    # 10k input, 2k 5m write, 30k read, 1k output on Opus 5.5
    u = TokenUsage(input_tokens=10_000, cache_creation_5m_tokens=2_000, cache_read_tokens=30_000, output_tokens=1_000)
    expected = (10_000 * 4 + 2_000 * 5 + 30_000 * 0.20 + 1_000 * 20) / M
    assert cost_usd("claude-opus-5-5", u) == pytest.approx(expected)
    assert cost_usd("claude-opus-5-5", u, batch=True) == pytest.approx(expected / 2)


def test_usage_from_real_sdk_usage_with_ttl_breakdown():
    u = anthropic.types.Usage(
        input_tokens=100, output_tokens=40, cache_read_input_tokens=900, cache_creation_input_tokens=300,
        cache_creation=anthropic.types.CacheCreation(ephemeral_5m_input_tokens=100, ephemeral_1h_input_tokens=200),
    )
    tu = usage_from_sdk(u)
    assert tu == TokenUsage(100, 100, 200, 900, 40)
    assert tu.cache_creation_tokens == 300


def test_usage_without_breakdown_prices_writes_as_5m():
    tu = usage_from_sdk(anthropic.types.Usage(input_tokens=1, output_tokens=1, cache_creation_input_tokens=50))
    assert tu.cache_creation_5m_tokens == 50 and tu.cache_creation_1h_tokens == 0


def test_message_cost_sums_fallback_iterations_at_each_models_price():
    usage = SimpleNamespace(
        input_tokens=1000, output_tokens=200, cache_read_input_tokens=0, cache_creation_input_tokens=0,
        iterations=[
            {"type": "message", "model": "claude-opus-5-5", "input_tokens": 1000, "output_tokens": 50,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
            {"type": "fallback_message", "model": "claude-opus-4-8", "input_tokens": 1000, "output_tokens": 200,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        ],
    )
    msg = SimpleNamespace(model="claude-opus-4-8", usage=usage)
    total, tu, attempts = message_cost("claude-opus-5-5", msg)
    expected = (1000 * 4 + 50 * 20) / M + (1000 * 5 + 200 * 25) / M
    assert total == pytest.approx(expected)
    assert [a.model for a in attempts] == ["claude-opus-5-5", "claude-opus-4-8"]
    assert tu.output_tokens == 250


def test_unknown_model_is_strict_by_default():
    with pytest.raises(UnknownModel):
        price_for("claude-imaginary-9")
    assert price_for("claude-imaginary-9", strict=False) == max(PRICING.values(), key=lambda p: p.output)
    assert price_for("anthropic.claude-haiku-4-5") == PRICING["claude-haiku-4-5"]


def test_dated_snapshot_in_a_response_uses_the_alias_price():
    assert price_for("claude-haiku-4-5-20251001", strict=False) == PRICING["claude-haiku-4-5"]


def test_worst_case_and_fallback_bound():
    base = worst_case_usd("claude-opus-5-5", 1000, 1000)
    assert base == pytest.approx((1000 * 4 + 1000 * 20) / M)
    # Both attempts are billed: Opus 5.5, then Opus 5 / 4.8 with the first output as extra input.
    with_fb = worst_case_usd("claude-opus-5-5", 1000, 1000, fallbacks="default")
    assert with_fb == pytest.approx(base + (2000 * 5 + 1000 * 25) / M)
    listed = worst_case_usd("claude-opus-5-5", 1000, 1000,
                            fallbacks=[{"model": "claude-fable-5-1", "max_tokens": 500}, {"model": "claude-opus-5"}])
    assert listed == pytest.approx(base + (2000 * 10 + 500 * 50) / M + (2500 * 5 + 1000 * 25) / M)
    assert worst_case_usd("claude-haiku-4-5", 1000, 1000, batch=True) == pytest.approx(3000 / M)


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5",
                                   "claude-opus-5"])
def test_default_fallbacks_reserve_a_second_attempt_on_every_model_that_has_them(model):
    alone = worst_case_usd(model, 1000, 1000)
    assert worst_case_usd(model, 1000, 1000, fallbacks="default") == pytest.approx(alone + (2000 * 5 + 1000 * 25) / M)


def test_estimate_helpers():
    p = {"system": [{"type": "text", "text": "x" * 400, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
         "messages": [{"role": "user", "content": "hi"}]}
    assert cache_write_multiplier(p) == 2.0
    assert cache_write_multiplier({"messages": [], "cache_control": {"type": "ephemeral"}}) == 1.25
    assert cache_write_multiplier({"messages": []}) == 1.0
    assert heuristic_input_tokens(p) >= 100
    assert not has_media(p)
    img = {"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "u"}}]}]}
    assert has_media(img)
