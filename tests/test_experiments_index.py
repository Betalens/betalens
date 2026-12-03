"""SQL listing boundaries, migration and recovery of the disposable projection."""
import json
import sqlite3

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from betalens.experiments import ExperimentStore
from betalens.experiments.api import create_app
from betalens.experiments.catalog import factor_catalog, factor_history
from betalens.experiments.index import ArchiveIndex
from betalens.experiments.models import dumps
from betalens.experiments.snapshot import Snapshot


def test_warm_list_endpoints_never_read_lmdb(tmp_path, monkeypatch):
    with ExperimentStore(tmp_path / "archive") as store:
        factor = store.register_factor(key="alpha", name="测试因子")
        identity = store._save_snapshot(Snapshot(tables={"nav": pd.Series([1., 1.1])}), factor_id=factor)
        with TestClient(create_app(store.path)) as client:
            readonly = client.app.state.store
            ensure = readonly._ensure
            monkeypatch.setattr(readonly, "_ensure", lambda *a, **k: pytest.fail("A warm list touched LMDB"))
            for route in ("/api/catalog", "/api/factors", "/api/experiments", "/api/batches", f"/api/factors/{factor}/history"):
                response = client.get(route)
                assert response.status_code == 200, response.text
            rows = client.get("/api/experiments").json()["items"]
            assert "tables" not in rows[0] and "factor_snapshot" not in rows[0]
            monkeypatch.setattr(readonly, "_ensure", ensure)
            assert client.get(f"/api/experiments/{identity}").json()["tables"]["nav"]["rows"] == 2


def test_missing_index_migrates_and_updates_then_can_be_rebuilt(tmp_path):
    with ExperimentStore(tmp_path / "archive") as store:
        factor = store.register_factor(key="alpha", name="测试因子")
        first = store._save_snapshot(Snapshot(metrics={"夏普比率": 1.}), factor_id=factor)
        index = ArchiveIndex(store)
        assert index.query()["items"][0]["id"] == first
        second = store._save_snapshot(Snapshot(metrics={"夏普比率": 2.}), factor_id=factor)
        assert index.query()["total"] == 2
        assert factor_catalog(index, basis="latest")["items"][0]["source"]["experiment_id"] == second
        store.update_factor(factor, name="已更新")
        assert index.get_factor(factor)["name"] == "已更新"
        index.path.unlink()
        rebuilt = ArchiveIndex(store)
        assert {r["id"] for r in rebuilt.query()["items"]} == {first, second}


def test_unjournaled_legacy_write_and_index_commit_gap_recover(tmp_path):
    with ExperimentStore(tmp_path / "archive") as store:
        factor = store.register_factor(key="alpha", name="测试因子")
        store._save_snapshot(Snapshot(), factor_id=factor)
        index = ArchiveIndex(store)
        # Simulate an older writer that cannot publish a journal entry.
        env, dbs = store._ensure()
        legacy = {**store.query()["items"][0], "id": "legacy"}
        with env.begin(write=True) as txn:
            txn.put(b"legacy", dumps(legacy), db=dbs["records"])
        store._save_snapshot(Snapshot(), factor_id=factor)
        assert index.query()["total"] == 3
        # Roll back only the SQL watermark to simulate a crash between commits.
        with sqlite3.connect(index.path) as sql:
            sql.execute("UPDATE state SET value='stale' WHERE key='signature'")
        assert ArchiveIndex(store).query()["total"] == 3


def test_incremental_refresh_replays_only_changed_records(tmp_path, monkeypatch):
    with ExperimentStore(tmp_path / "archive") as store:
        factor = store.register_factor(key="alpha", name="测试因子")
        store._save_snapshot(Snapshot(), factor_id=factor)
        index = ArchiveIndex(store)
        upsert = index._upsert
        changes = []
        def observed(sql, table, doc):
            changes.append((table, doc["id"]))
            return upsert(sql, table, doc)
        monkeypatch.setattr(index, "_upsert", observed)
        for _ in range(2):
            changes.clear()
            identity = store._save_snapshot(Snapshot(), factor_id=factor)
            index.refresh()
            assert changes == [("records", identity)]


def test_execution_time_is_independent_of_metric_source_and_timezone(tmp_path):
    with ExperimentStore(tmp_path / "archive") as store:
        factor = store.register_factor(key="alpha", name="测试因子")
        raw = store._save_snapshot(Snapshot(tables={"nav": pd.Series([1., 1.1])}, metrics={"夏普比率": 1.}), factor_id=factor,
                                   metadata={"run_started_at": "2025-01-02T10:00:00+08:00"})
        recent = store._save_snapshot(Snapshot(metrics={"sharpe": 7.}), factor_id=factor, kind="mining",
                                      metadata={"run_started_at": "2025-01-03T01:00:00Z"})
        row = factor_catalog(ArchiveIndex(store))["items"][0]
        assert row["source"]["experiment_id"] == raw
        assert row["latest_run_at"] == "2025-01-03T01:00:00+00:00"
        assert row["latest_run_basis"] == "run_started_at"
        assert factor_history(ArchiveIndex(store), factor)["items"][0]["id"] == recent
        old = store.register_factor(key="old", name="旧记录")
        store._save_snapshot(Snapshot(), factor_id=old, metadata={"run_started_at": "invalid"})
        assert factor_catalog(ArchiveIndex(store), search="旧记录")["items"][0]["latest_run_basis"] == "archived_at"


def test_source_yaml_metadata_is_live_but_historical_config_is_immutable(tmp_path, monkeypatch):
    root = tmp_path / "factors"
    source = root / "alpha/sample/factor_sample.yaml"
    source.parent.mkdir(parents=True)
    source.write_text("meta:\n  class: alpha\n  name: sample\n  display_name: 中文名\n  logic: 来源说明\n")
    monkeypatch.setenv("BETALENS_FACTOR_ROOT", str(root))
    with ExperimentStore(tmp_path / "archive") as store:
        factor = store.register_factor(key="alpha:sample:cross_sectional", name="sample")
        config = {"meta": {"class": "alpha", "name": "sample", "display_name": "归档中文名"}, "parameters": {"window": 20}}
        identity = store._save_snapshot(Snapshot(), factor_id=factor, config=config)
        index = ArchiveIndex(store)
        assert index.get_factor(factor)["name"] == "中文名"
        source.write_text(source.read_text().replace("中文名", "更新后的中文名"))
        assert index.get_factor(factor)["name"] == "更新后的中文名"
        assert store.get(identity)["config"]["meta"]["display_name"] == "归档中文名"
        source.unlink()
        assert index.get_factor(factor)["name"] == "归档中文名"


def test_column_filter_facets_cover_all_pages_and_keep_missing_metrics_last(tmp_path):
    with ExperimentStore(tmp_path / "archive") as store:
        for number, category in enumerate(("动量", "动量", "价值")):
            factor = store.register_factor(key=str(number), name=f"因子{number}", category=category)
            store._save_snapshot(Snapshot(metrics={"sharpe": number} if number else {}), factor_id=factor)
        index = ArchiveIndex(store)
        response = factor_catalog(index, page_size=1)
        assert response["facets"]["category"] == ["价值", "动量"]
        filtered = factor_catalog(index, filters={"category": ["动量"], "sharpe": {"positive": True}})
        assert filtered["total"] == 1
        assert factor_catalog(index, filters={"category": []})["total"] == 0
        assert factor_catalog(index, filters={"sharpe": [None]})["total"] == 1
        for descending in (True, False):
            assert factor_catalog(index, sort_by="sharpe", descending=descending)["items"][-1]["metrics"]["sharpe"] is None
        with TestClient(create_app(store.path)) as client:
            assert client.get("/api/catalog", params={"filters": json.dumps({"unknown": ["x"]})}).status_code == 400
