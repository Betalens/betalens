"""Presentation isolation, scalar fidelity, sampling and bounded resource caching."""
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from betalens.analyst import Analyst, presentation as p
from betalens.analyst.chart_resources import (MemorySource, FileSource, SourceRef, ResourceCache,
    archive_summary, build_resource, frame_resource, live_metrics, minmax_indices, source_table_page)
from betalens.experiments import ExperimentStore
from betalens.experiments.api import create_app
from test_experiments_presentation import rich_run, chart
from test_experiments import bt, config


def test_summary_reads_no_artifacts(tmp_path, bt, monkeypatch):
    with ExperimentStore(tmp_path) as store:
        factor = store.register_factor(key="f", name="f")
        identity = store.save_run(rich_run(bt), factor_id=factor, config=config())
        with TestClient(create_app(tmp_path)) as client:
            monkeypatch.setattr(ExperimentStore, "read_table", lambda *a, **k: pytest.fail("summary read a table"))
            monkeypatch.setattr(ExperimentStore, "read_extras", lambda *a, **k: pytest.fail("summary read extras"))
            response = client.get(f"/api/experiments/{identity}/summary")
            assert response.status_code == 200
            assert len(response.content) < 12000
            assert response.json()["chartCatalog"]
            assert "charts" not in response.json()


def test_nav_reads_only_nav_and_etag_works(tmp_path, bt, monkeypatch):
    with ExperimentStore(tmp_path) as store:
        factor = store.register_factor(key="f", name="f")
        identity = store.save_run(rich_run(bt), factor_id=factor, config=config())
        with TestClient(create_app(tmp_path)) as client:
            original = ExperimentStore.read_table
            def read(self, identity, name, **kwargs):
                assert name == "nav"
                return original(self, identity, name, **kwargs)
            monkeypatch.setattr(ExperimentStore, "read_table", read)
            source = FileSource(SourceRef("archive", str(tmp_path), identity))
            try:
                assert build_resource(source, "nav")["columns"]["nav"] == bt.nav.tolist()
            finally:
                source.close()
            chart(client, identity, "nav")
            response = client.get(f"/api/experiments/{identity}/charts/nav")
            assert response.status_code == 200
            assert client.get(f"/api/experiments/{identity}/charts/nav", headers={"If-None-Match": response.headers["etag"]}).status_code == 304
            assert client.get(f"/api/experiments/{identity}/charts/missing").status_code == 404


def test_live_metrics_equal_full_summary(bt):
    run = rich_run(bt)
    assert live_metrics(run.analyst) == p.build_metrics(run.analyst, bt)


def test_snapshot_survives_releasing_engine_and_does_not_mutate_inputs(tmp_path, bt):
    run = rich_run(bt)
    before = bt.nav.copy()
    source = MemorySource(bt, run.factor_values, names={"000001.SZ": "名称"})
    expected = build_resource(source, "nav")
    assert source.save(tmp_path)
    del source, run
    ref = SourceRef("snapshot", str(tmp_path), "run")
    restored = FileSource(ref)
    actual = build_resource(restored, "nav")
    assert actual["columns"] == expected["columns"]
    assert build_resource(restored, "holdings")["table"][0]["name"] == "名称(000001.SZ)"
    pd.testing.assert_series_equal(bt.nav, before)


def test_sampling_preserves_extrema_and_null_boundaries():
    n = 20000
    a = np.sin(np.arange(n) / 100)
    a[1234] = 100.; a[1278] = -100.; a[8000:8010] = np.nan
    frame = pd.DataFrame({"a": a, "b": -a}, index=pd.bdate_range("2000-01-01", periods=n))
    indices = minmax_indices(frame, 400)
    assert {0, n - 1, 1234, 1278, 7999, 8000, 8009, 8010}.issubset(set(indices))
    resource = frame_resource(frame, width=100)
    assert resource["sampled"] and resource["rawCount"] == n
    assert 100. in resource["columns"]["a"] and None in resource["columns"]["a"]
    exact = frame_resource(frame.iloc[:10], width=100)
    assert exact["rawIndices"] == list(range(10))


def test_lru_singleflight_eviction_and_invalidation():
    cache = ResourceCache(max_bytes=6)
    ref = SourceRef("snapshot", "/tmp/unused", "a")
    a = cache.key(ref, "nav", {})
    b = cache.key(ref, "dailyPnl", {})
    cache.put(a, b"1234"); cache.put(b, b"5678")
    assert a not in cache.entries and cache.bytes == 4
    future = Future()
    calls = []
    cache.pool = SimpleNamespace(submit=lambda *args: calls.append(args) or future,
                                 shutdown=lambda **kwargs: None)
    assert cache.get(ref, "nav") is None
    assert cache.get(ref, "nav") is None
    assert len(calls) == 1
    future.set_result(b"abc")
    assert cache.get(ref, "nav") == b"abc"
    assert cache.bytes <= 6
    cache.invalidate(ref)
    assert not cache.entries and not cache.pending and cache.bytes == 0
    cache.close()


def test_paged_positions_match_shared_contract(bt):
    with p.archived_names({}):
        expected = p.build_position_table(bt)
    result = source_table_page(MemorySource(bt), "positions", page=2, size=3)
    assert result["rows"] == expected[3:6]
    assert result["total"] == len(expected)
    assert result["columns"] == list(expected[0])


def test_completed_workers_stay_bounded_and_invalidated_workers_cannot_repopulate():
    cache = ResourceCache(max_bytes=6)
    future = Future()
    cache.pool = SimpleNamespace(submit=lambda *a: future, shutdown=lambda **kw: None)
    ref = SourceRef("snapshot", "/tmp/unused", "a")
    cache.get(ref, "nav")
    future.set_running_or_notify_cancel()
    cache.invalidate(ref)
    future.set_result(b"abc")
    assert not cache.entries and not cache.pending
    future = Future()
    cache.get(ref, "nav")
    future.set_result(b"too large")
    assert not cache.entries and cache.bytes == 0
    with pytest.raises(RuntimeError, match="budget"):
        cache.get(ref, "nav")
    cache.close()
    with pytest.raises(RuntimeError, match="closed"):
        cache.get(ref, "nav")


def test_timing_nav_skips_prediction_and_preserves_financial_values(bt, monkeypatch):
    run = rich_run(bt)
    expected = p.build_timing_payload(bt, run.factor_values)
    monkeypatch.setattr(p, "_timing_prediction_payload", lambda *a: {
        "metrics": dict.fromkeys(("ic", "icir", "ic_win_rate", "beta", "beta_p", "r2")),
        "charts": {"predictionScatter": [], "prediction": []}} if a[0] is None else pytest.fail("NAV calculated prediction"))
    source = MemorySource(bt, run.factor_values)
    nav = build_resource(source, "timingNav")
    assert nav["columns"]["price"] == [row["price"] for row in expected["charts"]["navPrice"]]
    assert nav["metrics"] == [m for m in expected["metrics"] if m["group"] != "prediction"]
    pnl = build_resource(source, "timingPnl")
    assert pnl["columns"]["drawdown"] == [row["drawdown"] for row in expected["charts"]["drawdown"]]


@pytest.mark.parametrize("date_from,date_to", [("invalid", None), ("2025-2-1", None), ("2025-02-02", "2025-01-01")])
def test_invalid_dates_fail_before_enqueuing(date_from, date_to):
    cache = ResourceCache()
    with pytest.raises(ValueError):
        cache.get(SourceRef("snapshot", "/tmp/unused", "a"), "nav", date_from=date_from, date_to=date_to)
    assert cache.pool is None
    cache.close()
