"""High-precision Decimal versioned pricing snapshots and cost calculator (CNY)."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Iterable

ONE_MILLION = Decimal("1000000")
SIX_DP = Decimal("0.000001")


@dataclass(frozen=True)
class ModelPriceSnapshot:
    model: str
    version_tag: str
    input_per_1m: Decimal
    cache_read_per_1m: Decimal
    output_per_1m: Decimal
    currency: str = "CNY"


DEFAULT_PRICE_TABLE: dict[str, ModelPriceSnapshot] = {
    "deepseek-chat": ModelPriceSnapshot(
        model="deepseek-chat",
        version_tag="2026-q4-v1",
        input_per_1m=Decimal("2.0000"),
        cache_read_per_1m=Decimal("0.5000"),
        output_per_1m=Decimal("8.0000"),
    ),
    "deepseek-reasoner": ModelPriceSnapshot(
        model="deepseek-reasoner",
        version_tag="2026-q4-v1",
        input_per_1m=Decimal("4.0000"),
        cache_read_per_1m=Decimal("1.0000"),
        output_per_1m=Decimal("16.0000"),
    ),
    "gpt-4o-mini": ModelPriceSnapshot(
        model="gpt-4o-mini",
        version_tag="2026-q4-v1",
        input_per_1m=Decimal("1.1000"),
        cache_read_per_1m=Decimal("0.5500"),
        output_per_1m=Decimal("4.4000"),
    ),
    "gpt-4o": ModelPriceSnapshot(
        model="gpt-4o",
        version_tag="2026-q4-v1",
        input_per_1m=Decimal("18.0000"),
        cache_read_per_1m=Decimal("9.0000"),
        output_per_1m=Decimal("72.0000"),
    ),
}


def resolve_price(model: str, table: dict[str, ModelPriceSnapshot] | None = None) -> ModelPriceSnapshot:
    """Resolve exact model rate first, then prefix alias, else safe zero-price sentinel."""
    lookup = table or DEFAULT_PRICE_TABLE
    name = (model or "").strip().lower()
    if name in lookup:
        return lookup[name]
    for key, snap in lookup.items():
        if name.startswith(key):
            return snap
    return ModelPriceSnapshot(
        model=model or "unknown",
        version_tag="missing",
        input_per_1m=Decimal("0"),
        cache_read_per_1m=Decimal("0"),
        output_per_1m=Decimal("0"),
    )


def compute_cost_cny(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    cache_read_tokens: int = 0,
    snapshot: ModelPriceSnapshot,
) -> Decimal:
    """Calculate exact CNY cost using Decimal arithmetic (cache hits priced separately)."""
    uncached_prompt = max(0, int(prompt_tokens) - int(cache_read_tokens))
    cached = max(0, min(int(prompt_tokens), int(cache_read_tokens)))
    completion = max(0, int(completion_tokens))

    cost = (
        Decimal(uncached_prompt) * snapshot.input_per_1m
        + Decimal(cached) * snapshot.cache_read_per_1m
        + Decimal(completion) * snapshot.output_per_1m
    ) / ONE_MILLION
    return cost.quantize(SIX_DP, rounding=ROUND_HALF_UP)


def aggregate_node_usage(records: Iterable[dict]) -> dict:
    """Aggregate token usage and CNY cost by agent node and overall."""
    by_node: dict[str, dict] = {}
    total_prompt = 0
    total_cache = 0
    total_completion = 0
    total_cost = Decimal("0")

    for rec in records:
        node = rec["node_name"]
        p = int(rec.get("prompt_tokens", 0))
        c = int(rec.get("cache_read_tokens", 0))
        o = int(rec.get("completion_tokens", 0))
        cost = Decimal(str(rec.get("cost_cny", "0")))

        total_prompt += p
        total_cache += c
        total_completion += o
        total_cost += cost

        bucket = by_node.setdefault(
            node,
            {
                "node_name": node,
                "model": rec.get("model", ""),
                "calls": 0,
                "prompt_tokens": 0,
                "cache_read_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_cny": Decimal("0"),
            },
        )
        bucket["calls"] += 1
        bucket["prompt_tokens"] += p
        bucket["cache_read_tokens"] += c
        bucket["completion_tokens"] += o
        bucket["total_tokens"] += p + o
        bucket["cost_cny"] += cost

    nodes = [
        {**b, "cost_cny": float(b["cost_cny"].quantize(SIX_DP))}
        for b in by_node.values()
    ]
    return {
        "currency": "CNY",
        "prompt_tokens": total_prompt,
        "cache_read_tokens": total_cache,
        "completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
        "cost_cny": float(total_cost.quantize(SIX_DP)),
        "by_node": nodes,
    }
