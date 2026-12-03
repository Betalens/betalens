"""Persistent annotations and exact research parameter groups without LMDB writes."""
import copy

import pytest
from fastapi.testclient import TestClient

from betalens.experiments import ExperimentStore
from betalens.experiments.api import create_app
from betalens.experiments.favorites import Favorites, parameter_group_id
from betalens.experiments.index import ArchiveIndex
from betalens.experiments.snapshot import Snapshot


@pytest.fixture
def archive(tmp_path):
    with ExperimentStore(tmp_path / "archive.lmdb") as store:
        factor = store.register_factor(key="momentum", name="动量因子", category="动量")
        config = {"meta": {"name": "momentum"}, "factor_spec": {"compute_kwargs": {"window": 20}, "neutralize": False},
                  "weight": {"mode": "classic-long-short"}, "run": {"start_date": "2020-01-01", "output_dir": "/old"}}
        identity = store._save_snapshot(Snapshot(metrics={"sharpe": 1.2}), factor_id=factor,
                                        config=config, parameters={"window": 20})
        yield store, factor, identity, config


def test_crud_is_idempotent_and_persists_across_service_restart_and_index_rebuild(archive):
    store, factor, experiment, _ = archive
    with TestClient(create_app(store.path)) as client:
        response = client.put("/api/favorites", json={"kind": "experiment", "experiment_id": experiment,
            "title": "重点实验", "tags": ["重点", "低换手", "重点"], "notes": "待复核\n保留这条研究结论"})
        assert response.status_code == 200, response.text
        saved = response.json()
        assert saved["tags"] == ["重点", "低换手"]
        again = client.put("/api/favorites", json={"kind": "experiment", "experiment_id": experiment}).json()
        assert again["id"] == saved["id"] and again["notes"] == saved["notes"]
        assert client.patch(f"/api/favorites/{saved['id']}", json={"title": "复核完成", "tags": ["已复核"]}).status_code == 200
        index_path = client.app.state.index.path
        favorites_path = client.app.state.favorites.path
        assert favorites_path != index_path
    index_path.unlink()
    with TestClient(create_app(store.path)) as client:
        body = client.get("/api/favorites", params={"tag": "已复核"}).json()
        assert len(body["items"]) == 1
        assert body["items"][0]["title"] == "复核完成" and body["items"][0]["notes"] == saved["notes"]
        assert client.get("/api/favorites", params={"tag": "未使用"}).json()["items"] == []
        assert client.delete(f"/api/favorites/{saved['id']}").status_code == 204
        assert client.get("/api/favorites").json()["items"] == []


def test_parameter_group_matches_repeated_runs_but_keeps_distinct_research_settings_separate(archive):
    store, factor, experiment, config = archive
    favorites = Favorites(ArchiveIndex(store))
    group = favorites.save({"kind": "parameter_group", "experiment_id": experiment})
    same = copy.deepcopy(config)
    same["meta"] = {"name": "renamed", "description": "仅显示信息"}
    same["experiment_export"] = {"enabled": True}
    same["run"].update(output_dir="/new", dump_excel=True, report_html=False)
    repeated = store._save_snapshot(Snapshot(), factor_id=factor, config=same, parameters={"window": 20})
    assert favorites.save({"kind": "parameter_group", "experiment_id": repeated})["id"] == group["id"]
    for section, key, value in (("factor_spec", "neutralize", True), ("weight", "mode", "freeplay"),
                                ("run", "start_date", "2021-01-01")):
        different = copy.deepcopy(config)
        different[section][key] = value
        other = store._save_snapshot(Snapshot(), factor_id=factor, config=different, parameters={"window": 20})
        assert parameter_group_id(store.get(other)) != group["group_id"]
    other = store.register_factor(key="other", name="另一因子", category="动量")
    store._save_snapshot(Snapshot(), factor_id=other, config=config, parameters={"window": 20})
    records = favorites.records(group["id"])
    assert records["total"] == 2 and {doc["id"] for doc in records["items"]} == {experiment, repeated}
    assert favorites.list()["items"][0]["record_count"] == 2


def test_category_factor_and_derived_factor_favorites_include_new_records(archive):
    store, factor, experiment, config = archive
    derived = store.derive_factor(factor, key="momentum20", name="20日动量", locks={"parameters.window": 20})
    other = store.register_factor(key="other", name="其他因子", category="价值")
    store._save_snapshot(Snapshot(), factor_id=other)
    favorites = Favorites(ArchiveIndex(store))
    category = favorites.save({"kind": "category", "category": "动量"})
    root = favorites.save({"kind": "factor", "factor_id": factor})
    locked = favorites.save({"kind": "factor", "factor_id": derived})
    store._save_snapshot(Snapshot(), factor_id=factor, config=config, parameters={"window": 60})
    listed = {item["id"]: item for item in favorites.list()["items"]}
    assert listed[category["id"]]["record_count"] == 2
    assert listed[root["id"]]["record_count"] == 2
    assert listed[locked["id"]]["record_count"] == 1
    assert favorites.records(locked["id"])["items"][0]["id"] == experiment


def test_favorites_use_only_sql_and_never_modify_archive(archive, monkeypatch):
    store, factor, experiment, _ = archive
    env, _ = store._ensure()
    transaction = env.info()["last_txnid"]
    with TestClient(create_app(store.path)) as client:
        monkeypatch.setattr(client.app.state.store, "_ensure", lambda: pytest.fail("Favorites touched LMDB"))
        for target in ({"kind": "category", "category": "动量"}, {"kind": "factor", "factor_id": factor},
                       {"kind": "experiment", "experiment_id": experiment}, {"kind": "parameter_group", "experiment_id": experiment}):
            response = client.put("/api/favorites", json=target)
            assert response.status_code == 200, response.text
            assert client.get(f"/api/favorites/{response.json()['id']}/records").status_code == 200
        assert len(client.get("/api/favorites").json()["items"]) == 4
    assert env.info()["last_txnid"] == transaction


def test_validation_and_missing_targets_do_not_erase_notes(archive):
    store, factor, experiment, _ = archive
    with TestClient(create_app(store.path)) as client:
        for body in ({"kind": "unknown"}, {"kind": "category", "category": "missing"},
                     {"kind": "factor", "factor_id": factor, "tags": "bad"},
                     {"kind": "factor", "factor_id": factor, "notes": 123},
                     {"kind": "factor", "factor_id": factor, "tags": [" "]}):
            assert client.put("/api/favorites", json=body).status_code == 400
        assert client.put("/api/favorites", json={"kind": "experiment", "experiment_id": "missing"}).status_code == 404
        saved = client.put("/api/favorites", json={"kind": "experiment", "experiment_id": experiment, "notes": "保留备注"}).json()
        assert client.patch(f"/api/favorites/{saved['id']}", json={"factor_id": "other"}).status_code == 400
        assert client.get("/api/favorites/missing/records").status_code == 404
        # An archive can be replaced; annotations survive even when their target disappears.
        env, dbs = store._ensure()
        with env.begin(write=True) as txn:
            txn.delete(experiment.encode(), db=dbs["records"])
        item = client.get("/api/favorites").json()["items"][0]
        assert item["available"] is False and item["notes"] == "保留备注"
        assert client.patch(f"/api/favorites/{saved['id']}", json={"notes": "仍可编辑"}).status_code == 200
