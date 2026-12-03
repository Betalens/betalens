"""Rebuildable SQLite summaries. Original configurations and artifacts stay in LMDB."""
from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading

import yaml

from .models import dumps, loads


def run_time(doc):
    """Use an actual execution timestamp; never confuse it with the backtest period."""
    metadata = doc.get("metadata", {})
    context = metadata.get("archive_context", {})
    for value in (metadata.get("run_started_at"), metadata.get("started_at"),
                  context.get("run_started_at"), context.get("provenance", {}).get("run_started_at")):
        if value:
            try:
                stamp = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=dt.timezone(dt.timedelta(hours=8)))
                return stamp.astimezone(dt.timezone.utc).isoformat(), "run_started_at"
            except ValueError:
                continue
    return doc["created_at"], "archived_at"


def factor_display(factor, meta, source=""):
    result = dict(factor)
    metadata = dict(factor.get("metadata", {}))
    chinese = next((meta.get(key) for key in ("display_name", "name_zh", "name_cn", "cn_name", "chinese_name")
                    if isinstance(meta.get(key), str) and meta[key].strip()), None)
    if not factor.get("parent_id"):
        result["name"] = chinese or factor["name"]
        result["description"] = str(meta.get("description") or meta.get("logic") or factor.get("description") or meta.get("formula") or "")
    metadata.update(display_name_missing=not bool(chinese or any("\u4e00" <= c <= "\u9fff" for c in result["name"])),
                    source_config=source, formula=meta.get("formula"), source=meta.get("source"))
    result["metadata"] = metadata
    return result


class ArchiveIndex:
    """A disposable SQL projection; a journal closes the LMDB/SQLite commit gap.

    A legacy archive is scanned once. Later changes replay summary journal entries.
    Warm list requests check a file signature and query SQL without reading LMDB.
    """

    VERSION = "1"

    def __init__(self, store, *, path=None):
        self.store = store
        self.path = Path(path) if path else store.path.with_suffix(store.path.suffix + ".sqlite3")
        self._lock = threading.RLock()
        self._catalogs = {}
        self._source_cache = {}
        try:
            self._initialize()
        except sqlite3.OperationalError:
            # Read-only media can still be browsed, with summaries in the user's cache.
            cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "betalens/experiments"
            cache.mkdir(parents=True, exist_ok=True)
            self.path = cache / (hashlib.sha256(str(store.path).encode()).hexdigest() + ".sqlite3")
            self._initialize()
        self.refresh()

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(self.path, timeout=60)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self):
        with self.connection() as sql:
            sql.executescript("""
                CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS factors (id TEXT PRIMARY KEY, document TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS records (
                    id TEXT PRIMARY KEY, factor_id TEXT NOT NULL, batch_id TEXT,
                    kind TEXT, created_at TEXT, run_at TEXT, document TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS records_factor ON records(factor_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS records_batch ON records(batch_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS records_run ON records(run_at DESC);
                CREATE TABLE IF NOT EXISTS display_factors (id TEXT PRIMARY KEY, document TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, document TEXT NOT NULL);
            """)

    def _signature(self):
        stat = (self.store.path / "data.mdb").stat()
        return f"{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"

    def _upsert(self, sql, table, doc):
        if table == "records":
            # Filterable configuration and summary fields; never copy tables or raw values.
            summary = {k: v for k, v in doc.items() if k not in {"tables", "factor_snapshot", "content_hash"}}
            summary["run_at"], summary["run_time_basis"] = run_time(doc)
            sql.execute("INSERT OR REPLACE INTO records VALUES (?,?,?,?,?,?,?)",
                        (doc["id"], doc["factor_id"], doc.get("batch_id"), doc["kind"], doc["created_at"],
                         summary["run_at"], dumps(summary).decode()))
        else:
            sql.execute(f"INSERT OR REPLACE INTO {table} VALUES (?,?)", (doc["id"], dumps(doc).decode()))

    def refresh(self):
        with self._lock, self.connection() as sql:
            signature = self._signature()
            sql.execute("BEGIN IMMEDIATE")
            state = dict(sql.execute("SELECT key,value FROM state").fetchall())
            if state.get("signature") == signature and state.get("version") == self.VERSION:
                return
            env, dbs = self.store._ensure()
            with env.begin() as txn:
                sequence = txn.id()
                previous = int(state.get("transaction", -1))
                cursor = txn.cursor(dbs["indexes"])
                changes = []
                if cursor.set_range(f"sql:{previous + 1:020d}".encode()):
                    for key, value in cursor:
                        if not key.startswith(b"sql:"):
                            break
                        changes.append((int(key[4:]), loads(value)))
                continuous = len(changes) == sequence - previous and all(n == previous + i + 1 for i, (n, _) in enumerate(changes))
                archive_identity = ":".join(signature.split(":")[:2])
                rebuild = (state.get("version") != self.VERSION or state.get("identity") != archive_identity
                           or previous > sequence or not continuous)
                if rebuild:
                    logging.getLogger(__name__).info("Building SQLite experiment summaries from %s", self.store.path)
                    for table in ("factors", "records", "batches"):
                        sql.execute(f"DELETE FROM {table}")
                        for _, value in txn.cursor(dbs[table]):
                            self._upsert(sql, table, loads(value))
                else:
                    for _, entries in changes:
                        for table, identity in entries:
                            value = txn.get(identity.encode(), db=dbs[table])
                            if value is not None:
                                self._upsert(sql, table, loads(value))
                sql.executemany("INSERT OR REPLACE INTO state VALUES (?,?)", [
                    ("transaction", str(sequence)), ("signature", signature), ("version", self.VERSION), ("identity", archive_identity)])
            self._catalogs.clear()

    def _documents(self, table):
        with self.connection() as sql:
            order = " ORDER BY created_at DESC,id DESC" if table == "records" else ""
            return [json.loads(row[0]) for row in sql.execute(f"SELECT document FROM {table}{order}")]

    def all_records(self):
        return self._documents("records")

    def get_record(self, identity):
        self.refresh()
        with self.connection() as sql:
            row = sql.execute("SELECT document FROM records WHERE id=?", (identity,)).fetchone()
        if not row:
            raise KeyError(identity)
        return json.loads(row[0])

    def _source_meta(self, factor, docs):
        root = Path(os.environ["BETALENS_FACTOR_ROOT"]).expanduser() if os.environ.get("BETALENS_FACTOR_ROOT") else None
        candidates = []
        for doc in docs:
            if doc["factor_id"] != (factor.get("parent_id") or factor["id"]):
                continue
            provenance = doc.get("metadata", {})
            source = provenance.get("source_config") or provenance.get("archive_context", {}).get("provenance", {}).get("source_config")
            meta = doc.get("config", {}).get("meta", {})
            if root and meta.get("class") and meta.get("name"):
                candidates.append(root / str(meta["class"]) / str(meta["name"]) / f"factor_{meta['name']}.yaml")
            if source:
                candidates.append(Path(source))
            fallback = (meta, str(source or ""))
            break
        else:
            fallback = ({}, "")
        parts = factor["key"].split(":")
        if root and len(parts) == 3:
            candidates.append(root / parts[0] / parts[1] / f"factor_{parts[1]}.yaml")
        for path in dict.fromkeys(candidates):
            try:
                stat = path.stat()
                fingerprint = (stat.st_mtime_ns, stat.st_size)
                cached = self._source_cache.get(str(path))
                if cached and cached[0] == fingerprint:
                    return cached[1], str(path)
                config = yaml.safe_load(path.read_text(encoding="utf-8"))
                meta = config.get("meta", {}) if isinstance(config, dict) else {}
                # A mining workflow YAML is not the originating factor configuration.
                if isinstance(meta, dict) and meta.get("name") and meta.get("class"):
                    self._source_cache[str(path)] = (fingerprint, meta)
                    return meta, str(path)
            except (OSError, ValueError, yaml.YAMLError):
                continue
        return fallback

    def factors(self, *, search=""):
        self.refresh()
        result = []
        with self.connection() as sql:
            factors = self._documents("factors")
            docs = {f["id"]: row for f in factors
                    if (row := sql.execute("SELECT document FROM records WHERE factor_id=? ORDER BY created_at DESC,id DESC LIMIT 1",
                        (f.get("parent_id") or f["id"],)).fetchone())}
        displays = []
        for factor in factors:
            latest = docs.get(factor["id"])
            meta, source = self._source_meta(factor, [json.loads(latest[0])] if latest else [])
            display = factor_display(factor, meta, source)
            displays.append((display["id"], dumps(display).decode()))
            if search.casefold() in " ".join(str(display[k]) for k in ("key", "name", "category", "description")).casefold():
                result.append(display)
        with self.connection() as sql:
            existing = dict(sql.execute("SELECT id,document FROM display_factors").fetchall())
            changed = [(identity, document) for identity, document in displays if existing.get(identity) != document]
            if changed:
                sql.executemany("INSERT OR REPLACE INTO display_factors VALUES (?,?)", changed)
        return sorted(result, key=lambda f: (f["category"], f["parent_id"] or f["id"], bool(f["parent_id"]), f["name"]))

    def get_factor(self, identity):
        factor = next((f for f in self.factors() if f["id"] == identity), None)
        if factor is None:
            raise KeyError(identity)
        return factor

    def query(self, **options):
        from .store import query_documents
        self.refresh()
        factor = self.get_factor(options.get("factor_id")) if options.get("factor_id") else None
        return query_documents(self.all_records(), factor=factor, **options)

    def batches(self):
        self.refresh()
        return sorted(self._documents("batches"), key=lambda b: b["created_at"], reverse=True)

    def catalog_rows(self, basis, frequency, universe):
        from .catalog import build_catalog_rows
        self.refresh()
        factors = self.factors()
        key = (basis, frequency, universe, dumps(factors))
        with self._lock:
            if key not in self._catalogs:
                self._catalogs = {key: build_catalog_rows(self, factors, basis, frequency, universe)}
            return self._catalogs[key]
