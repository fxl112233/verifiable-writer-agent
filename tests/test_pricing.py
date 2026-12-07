"""Tests for Decimal versioned pricing snapshots and per-node cost aggregation."""

from decimal import Decimal
from pathlib import Path

from writer_agent.db import AppDatabase
from writer_agent.pricing import ModelPriceSnapshot, compute_cost_cny


def test_decimal_cost_with_cache_read():
    snap = ModelPriceSnapshot(
        model="deepseek-chat",
        version_tag="2026-q4-v1",
        input_per_1m=Decimal("2.0000"),
        cache_read_per_1m=Decimal("0.5000"),
        output_per_1m=Decimal("8.0000"),
    )
    # 1000 prompt tokens (400 cached -> 600 uncached) + 500 completion tokens
    # Cost = (600*2 + 400*0.5 + 500*8) / 1_000_000 = (1200 + 200 + 4000)/1e6 = 0.005400
    cost = compute_cost_cny(
        prompt_tokens=1000,
        cache_read_tokens=400,
        completion_tokens=500,
        snapshot=snap,
    )
    assert cost == Decimal("0.005400")


def test_price_version_change_does_not_mutate_historical_usage(tmp_path: Path):
    db = AppDatabase(tmp_path / "pricing.db")
    t = db.create_task(tenant_id="t1", brand_code="nebula_cloud", title="Cost test")
    rec1 = db.record_usage(
        task_id=t["id"],
        tenant_id="t1",
        brand_code="nebula_cloud",
        node_name="writer",
        model="deepseek-chat",
        prompt_tokens=1000,
        cache_read_tokens=0,
        completion_tokens=1000,
    )
    assert rec1["pricing_version"] == "2026-q4-v1"
    assert rec1["cost_cny"] == "0.010000"

    # Update pricing version to v2 (double prices)
    db.set_model_price(
        model="deepseek-chat",
        version_tag="2026-q4-v2",
        input_per_1m=Decimal("4.0000"),
        cache_read_per_1m=Decimal("1.0000"),
        output_per_1m=Decimal("16.0000"),
    )
    rec2 = db.record_usage(
        task_id=t["id"],
        tenant_id="t1",
        brand_code="nebula_cloud",
        node_name="fact_checker",
        model="deepseek-chat",
        prompt_tokens=1000,
        cache_read_tokens=0,
        completion_tokens=1000,
    )
    assert rec2["pricing_version"] == "2026-q4-v2"
    assert rec2["cost_cny"] == "0.020000"

    summary = db.get_task_usage(t["id"])
    assert summary["cost_cny"] == 0.03
    assert len(summary["by_node"]) == 2
