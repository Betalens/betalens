"""Durable user annotations, kept outside the rebuildable archive index."""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
import sqlite3

from .models import ArchiveError, digest, dumps, matches, now
from .store import query_documents


def parameter_selector(doc):
    """Retain research settings, including the tested period, without export paths."""
    config = copy.deepcopy(doc.get("config", {}))
    for key in ("meta", "experiment_export"):
        config.pop(key, None)
    if isinstance(config.get("run"), dict):
        for key in ("output_dir", "run_id", "dump_excel", "report_html", "to_excel", "to_html"):
            config["run"].pop(key, None)
    return {"parameters": doc.get("parameters", {}), "config": config}


def parameter_group_id(doc):
    return digest({"factor_id": doc["factor_id"], **parameter_selector(doc)})


class Favorites:
    def __init__(self, index):
        self.index = index
        # Do not put user notes in the disposable index or mutate original LMDB data.
        self.path = index.path.with_name(index.path.stem + ".favorites.sqlite3")
        with self.connection() as sql:
            sql.execute("CREATE TABLE IF NOT EXISTS favorites (id TEXT PRIMARY KEY, document TEXT NOT NULL)")

    @contextmanager
    def connection(self):
        sql = sqlite3.connect(self.path, timeout=30)
        try:
            yield sql
            sql.commit()
        except BaseException:
            sql.rollback()
            raise
        finally:
            sql.close()

    def get(self, identity):
        with self.connection() as sql:
            row = sql.execute("SELECT document FROM favorites WHERE id=?", (identity,)).fetchone()
        if not row:
            raise KeyError(identity)
        return json.loads(row[0])

    @staticmethod
    def _annotations(data):
        if set(data) - {"title", "tags", "notes"}:
            raise ArchiveError("Only title, tags and notes can be edited")
        result = {}
        for field, maximum in (("title", 200), ("notes", 10000)):
            if field in data:
                if not isinstance(data[field], str) or len(data[field]) > maximum:
                    raise ArchiveError(f"{field} must be text of at most {maximum} characters")
                result[field] = data[field].strip()
        if "tags" in data:
            tags = data["tags"]
            if (not isinstance(tags, list) or len(tags) > 32
                    or any(not isinstance(tag, str) or not tag.strip() or len(tag) > 64 for tag in tags)):
                raise ArchiveError("tags must contain at most 32 non-empty labels of at most 64 characters")
            result["tags"] = list(dict.fromkeys(tag.strip() for tag in tags))
        if "title" in result and not result["title"]:
            raise ArchiveError("Favorite title cannot be empty")
        return result

    def save(self, data):
        allowed = {"kind", "category", "factor_id", "experiment_id", "title", "tags", "notes"}
        if set(data) - allowed:
            raise ArchiveError("Unknown favorite field")
        kind = data.get("kind")
        target = {"kind": kind}
        annotations = self._annotations({k: v for k, v in data.items() if k in {"title", "tags", "notes"}})
        if kind == "category":
            category = data.get("category")
            if not isinstance(category, str) or not any(f["category"] == category for f in self.index.factors()):
                raise ArchiveError("Unknown factor category")
            target["category"] = category
            default_title = category + " · 因子分类"
            key = target
        elif kind == "factor":
            factor_id = data.get("factor_id")
            if not isinstance(factor_id, str):
                raise ArchiveError("factor_id is required")
            factor = self.index.get_factor(factor_id)
            target.update(factor_id=factor["id"], category=factor["category"])
            default_title = factor["name"]
            key = {"kind": kind, "factor_id": factor["id"]}
        elif kind in {"experiment", "parameter_group"}:
            experiment_id = data.get("experiment_id")
            if not isinstance(experiment_id, str):
                raise ArchiveError("experiment_id is required")
            doc = self.index.get_record(experiment_id)
            factor = self.index.get_factor(doc["factor_id"])
            target.update(factor_id=factor["id"], category=factor["category"], experiment_id=doc["id"])
            if kind == "parameter_group":
                target.update(group_id=parameter_group_id(doc), selector=parameter_selector(doc))
                key = {"kind": kind, "group_id": target["group_id"]}
                default_title = factor["name"] + " · 参数组"
            else:
                key = {"kind": kind, "experiment_id": doc["id"]}
                default_title = factor["name"] + " · " + doc["id"][:8]
        else:
            raise ArchiveError("Unknown favorite kind")
        identity = hashlib.sha256(dumps(key)).hexdigest()
        with self.connection() as sql:
            sql.execute("BEGIN IMMEDIATE")
            row = sql.execute("SELECT document FROM favorites WHERE id=?", (identity,)).fetchone()
            item = json.loads(row[0]) if row else {
                "id": identity, **target, "title": default_title, "tags": [], "notes": "", "created_at": now()}
            item.update(annotations, updated_at=now())
            sql.execute("INSERT OR REPLACE INTO favorites VALUES (?,?)", (identity, dumps(item).decode()))
        return item

    def update(self, identity, data):
        annotations = self._annotations(data)
        with self.connection() as sql:
            sql.execute("BEGIN IMMEDIATE")
            row = sql.execute("SELECT document FROM favorites WHERE id=?", (identity,)).fetchone()
            if not row:
                raise KeyError(identity)
            item = json.loads(row[0])
            item.update(annotations, updated_at=now())
            sql.execute("UPDATE favorites SET document=? WHERE id=?", (dumps(item).decode(), identity))
        return item

    def delete(self, identity):
        with self.connection() as sql:
            if not sql.execute("DELETE FROM favorites WHERE id=?", (identity,)).rowcount:
                raise KeyError(identity)

    def _matching(self, item, factors, documents):
        if item["kind"] == "category":
            roots = {f.get("parent_id") or f["id"] for f in factors.values() if f["category"] == item["category"]}
            return [doc for doc in documents if doc["factor_id"] in roots]
        if item["kind"] == "experiment":
            return [doc for doc in documents if doc["id"] == item["experiment_id"]]
        if item["kind"] == "parameter_group":
            return [doc for doc in documents if doc["factor_id"] == item["factor_id"]
                    and parameter_group_id(doc) == item["group_id"]]
        factor = factors.get(item["factor_id"])
        if not factor:
            return []
        return [doc for doc in documents if doc["factor_id"] == (factor.get("parent_id") or factor["id"])
                and matches({**doc["config"], "parameters": doc["parameters"]}, factor["locks"])]

    def list(self, *, kind="", tag=""):
        self.index.refresh()
        factors = {f["id"]: f for f in self.index.factors()}
        documents = self.index.all_records()
        with self.connection() as sql:
            items = [json.loads(row[0]) for row in sql.execute("SELECT document FROM favorites")]
        tags = sorted({label for item in items for label in item["tags"]})
        result = []
        for item in items:
            if kind and item["kind"] != kind or tag and tag not in item["tags"]:
                continue
            records = self._matching(item, factors, documents)
            latest = query_documents(records, sort_by="run_at", page_size=1)["items"]
            available = (any(f["category"] == item.get("category") for f in factors.values()) if item["kind"] == "category"
                         else item.get("factor_id") in factors if item["kind"] == "factor" else bool(records))
            result.append({**item, "record_count": len(records), "available": available,
                           "latest_experiment_id": latest[0]["id"] if latest else None})
        result.sort(key=lambda item: (item["updated_at"], item["id"]), reverse=True)
        return {"items": result, "tags": tags}

    def records(self, identity, *, page=1, page_size=200):
        item = self.get(identity)
        self.index.refresh()
        factors = {f["id"]: f for f in self.index.factors()}
        return query_documents(self._matching(item, factors, self.index.all_records()),
                               sort_by="run_at", page=page, page_size=page_size)
