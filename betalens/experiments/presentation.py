"""Offline adapter for the canonical Dashboard result contract."""
from __future__ import annotations

from collections import OrderedDict
import io
import threading

import pandas as pd

from .models import ArchiveError


class ArchiveView:
    def __init__(self, store, identity, scope="total"):
        self.store, self.identity, self.scope = store, identity, scope
        self.doc = store.get(identity)
        self.prefix = "" if scope == "total" else f"scopes/{scope}/"
        available = self.doc["metadata"].get("available_scopes", [])
        if scope != "total" and scope not in available:
            raise ArchiveError(f"Unknown captured scope: {scope}")
        self.metadata = self.doc["metadata"].get("scope_metadata", {}).get(scope, self.doc["metadata"])
        self.names = self.metadata.get("name_map", {})
    @property
    def has_nav(self):
        return any(self.prefix + name in self.doc["tables"] for name in ("nav", "analysis/nav"))

    def download(self, kind):
        if kind == "config":
            import yaml
            return yaml.safe_dump(self.doc["config"], allow_unicode=True).encode(), "application/yaml", "yaml"
        if not self.has_nav:
            raise ArchiveError("No captured backtest is available for this export")
        buffer = io.BytesIO()
        if kind == "report":
            self.store.to_analyst(self.identity, scope=self.scope).to_excel(buffer)
        elif kind == "dump":
            with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                pd.DataFrame({"key": list(self.metadata), "value": [str(v) for v in self.metadata.values()]}).to_excel(writer, sheet_name="meta", index=False)
                for name in self.doc["tables"]:
                    if not name.startswith(self.prefix):
                        continue
                    local = name[len(self.prefix):]
                    if "/" in local:
                        continue
                    frame = self.store.read_table(self.identity, name)
                    frame.to_excel(writer, sheet_name=local[:31])
        elif kind == "html":
            from html import escape
            analyst = self.store.to_analyst(self.identity, scope=self.scope)
            html = "<!doctype html><meta charset='utf-8'><h1>" + escape(analyst.name) + "</h1>" + analyst.summary_df().to_html(index=False)
            for index, (title, figure) in enumerate(analyst.interactive_plots().items()):
                html += "<h2>" + escape(title) + "</h2>" + figure.to_html(full_html=False, include_plotlyjs=True if index == 0 else False)
            return html.encode(), "text/html; charset=utf-8", "html"
        else:
            raise ArchiveError("Unknown result export")
        return buffer.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"


class ArchiveViews:
    """One immutable snapshot cached per server, bounded independently of run count."""
    def __init__(self, store):
        self.store, self.lock = store, threading.RLock()
        self.cache = OrderedDict()

    def get(self, identity, scope="total"):
        with self.lock:
            key = (identity, scope)
            if key not in self.cache:
                self.cache.clear()
                self.cache[key] = ArchiveView(self.store, identity, scope)
            return self.cache[key]
