"""Versioned, engine-independent presentation resources.

Sources are immutable backtest outputs, never reconstructed engines. Workers
receive file references only. Nothing here writes to an experiment archive.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
import hashlib
import json
import multiprocessing
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import presentation as p

VERSION = 1
CHARTS = {
    "nav": "收益净值曲线", "dailyPnl": "每日盈亏", "groupNav": "分组累计收益曲线",
    "groupFinal": "分组累计收益情况直方图", "annualTrade": "分年度交易表现",
    "timingNav": "净值 / 标的价格 / 仓位与买卖点", "timingPnl": "每日盈亏 / 回撤",
    "timingPrediction": "因子值与未来收益散点", "timingForward": "开仓后 N 日平均收益",
    "timingTrades": "交易盈亏分布", "profiling": "因子值分布诊断",
    "holdings": "调仓持仓", "diagnostics": "约束与中性化验证",
}
FIELDS = (
    "nav", "daily_returns", "daily_pnl_total", "daily_position_value", "daily_amount",
    "daily_weight", "actual_weight", "weight", "position", "equivalent_position", "daily_pnl",
    "daily_raw_price", "daily_price", "cost_price", "cost_ret", "rebalance_log", "trade_cycles",
    "risk_events", "synthetic_settlements", "research_group_nav", "execution_blocks",
    "delist_events", "valuation_adjustments", "factor_values", "pit_validation", "neutralize_stats",
)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64, datetime, date)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def encode(value):
    return json.dumps(clean(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def columns(records):
    if not records:
        return {}
    keys = list(dict.fromkeys(k for row in records for k in row))
    return {key: [clean(row.get(key)) for row in records] for key in keys}


def minmax_indices(frame, budget):
    """Shared indices preserve each series' extrema, endpoints and gap edges."""
    n = len(frame)
    if n <= budget:
        return np.arange(n)
    values = frame.to_numpy(dtype=float)
    chosen = {0, n - 1}
    finite = np.isfinite(values)
    edges = np.flatnonzero(np.any(finite[1:] != finite[:-1], axis=1))
    chosen.update(edges.tolist()); chosen.update((edges + 1).tolist())
    buckets = max(1, budget // max(2 * values.shape[1], 2))
    for chunk in np.array_split(np.arange(n), buckets):
        for j in range(values.shape[1]):
            valid = chunk[finite[chunk, j]]
            if len(valid):
                chosen.add(int(valid[np.argmin(values[valid, j])]))
                chosen.add(int(valid[np.argmax(values[valid, j])]))
    return np.array(sorted(chosen))


def frame_resource(frame, *, date_from=None, date_to=None, width=1200, sample=True):
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    if frame is None or frame.empty:
        return {"columns": {}, "rawCount": 0, "sampled": False, "rawIndices": []}
    frame = frame.sort_index().replace([np.inf, -np.inf], np.nan)
    if date_from:
        frame = frame.loc[frame.index >= pd.Timestamp(date_from)]
    if date_to:
        frame = frame.loc[frame.index < pd.Timestamp(date_to) + pd.Timedelta(days=1)]
    n = len(frame)
    indices = minmax_indices(frame, max(200, min(4 * width, 10000))) if sample else np.arange(n)
    part = frame.iloc[indices]
    return {"columns": {"date": part.index.strftime("%Y-%m-%d").tolist(),
                        **{str(k): clean(part[k].to_numpy()) for k in part}},
            "rawCount": n, "sampled": len(indices) < n, "rawIndices": indices.tolist()}


@dataclass(frozen=True)
class SourceRef:
    kind: str
    path: str
    identity: str
    scope: str = "total"


class FileSource:
    def __init__(self, ref):
        self.ref, self.store = ref, None
        if ref.kind == "archive":
            from betalens.experiments.store import ExperimentStore
            self.store = ExperimentStore(ref.path, readonly=True)
            try:
                self.doc = self.store.get(ref.identity)
            except Exception:
                self.close()
                raise
            if ref.scope != "total" and ref.scope not in self.doc["metadata"].get("available_scopes", []):
                self.close()
                raise ValueError(f"Unknown captured scope: {ref.scope}")
            self.metadata = self.doc["metadata"].get("scope_metadata", {}).get(ref.scope, self.doc["metadata"])
            self.prefix = "" if ref.scope == "total" else f"scopes/{ref.scope}/"
        else:
            self.doc = json.loads((Path(ref.path) / "source.json").read_text())
            self.metadata = self.doc["metadata"]
        self.names = self.metadata.get("name_map", {})

    def close(self):
        if self.store:
            self.store.close()

    def read(self, name):
        if self.store:
            for candidate in (self.prefix + name, self.prefix + "analysis/" + name):
                if candidate in self.doc["tables"]:
                    return self.store.read_table(self.ref.identity, candidate)
            return None
        meta = self.doc["tables"].get(name)
        if not meta:
            return None
        frame = pd.read_parquet(Path(self.ref.path) / f"{name}.parquet")
        return frame.iloc[:, 0].rename(meta.get("name")) if meta["kind"] == "series" else frame

    def bt(self, fields):
        bt = SimpleNamespace(**{k: v for k, v in self.metadata.items() if k not in FIELDS})
        for field in fields:
            value = self.read(field)
            if value is not None:
                setattr(bt, field, value)
        if not hasattr(bt, "daily_pnl_total") and getattr(bt, "daily_pnl", None) is not None:
            bt.daily_pnl_total = bt.daily_pnl.sum(axis=1)
        if self.store:
            bt.calculation_version = self.metadata.get("calculation_version", "archive")
        return bt


class MemorySource:
    def __init__(self, bt, factor_values=None, chart_data=None, names=None, diagnostics=None):
        self.backtest, self.factor_values, self.chart_data = bt, factor_values, chart_data or {}
        self.names, self.diagnostics = names or {}, diagnostics or {}
        self.metadata = {key: getattr(bt, key) for key in (
            "calculation_version", "execution_policy", "research_group_policy", "symbol",
        ) if hasattr(bt, key)}

    def bt(self, fields):
        return SimpleNamespace(**self.metadata, **{k: getattr(self.backtest, k) for k in fields
            if hasattr(self.backtest, k) and k not in self.metadata})

    def read(self, name):
        if name == "factor_values":
            return self.factor_values
        if name in self.diagnostics:
            return self.diagnostics[name]
        return getattr(self.backtest, name, None)

    def save(self, directory, cancelled=lambda: False):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tables = {}
        for name in FIELDS:
            if cancelled():
                return False
            value = self.read(name)
            if not isinstance(value, (pd.DataFrame, pd.Series)):
                continue
            # Precomputed chart data uses the same field contract as archives.
            if name == "research_group_nav" and "group_nav" in self.chart_data:
                value = self.chart_data["group_nav"]
            frame = value.to_frame(name="__value__") if isinstance(value, pd.Series) else value.copy(deep=False)
            frame.attrs = {}
            frame.to_parquet(directory / f"{name}.parquet")
            tables[name] = {"kind": "series" if isinstance(value, pd.Series) else "frame",
                            "name": getattr(value, "name", None), "rows": len(value)}
        if "research_group_nav" not in tables and isinstance(self.chart_data.get("group_nav"), pd.DataFrame):
            self.chart_data["group_nav"].to_parquet(directory / "research_group_nav.parquet")
            tables["research_group_nav"] = {"kind": "frame", "rows": len(self.chart_data["group_nav"])}
        if cancelled():
            return False
        (directory / "source.json").write_bytes(encode({"metadata": {**self.metadata, "name_map": self.names}, "tables": tables}))
        return True


def chart_catalog(strategy):
    ids = (["timingNav", "annualTrade", "timingPnl", "timingPrediction", "timingForward", "timingTrades"]
           if strategy == "timing" else ["nav", "dailyPnl", "groupNav", "groupFinal", "annualTrade", "profiling", "holdings"])
    return [{"id": key, "title": CHARTS[key]} for key in [*ids, "diagnostics"]]


def live_metrics(analyst):
    """Only visible scalar metrics; avoid the full holdings-statistics summary."""
    from . import metrics as m
    an = analyst.an
    nav, ret, ann, rf = an.nav, an.returns, an.annualizer, an.risk_free_rate
    data = {"累计收益": m.total_return(nav), "年化收益": m.performance_from_returns(ret, ann)["ann_ret"],
            "年化波动率": m.annualized_volatility(ret, ann), "夏普比率": m.sharpe_ratio(ret, rf, ann),
            "索提诺比率": m.sortino_ratio(ret, rf, ann), "最大回撤": m.max_drawdown(nav),
            "最大回撤区间": p._drawdown_interval(nav), "卡玛比率": m.calmar_ratio(nav, ann),
            "日胜率": (ret > 0).mean() if len(ret) else np.nan}
    if an.daily_pnl is not None and not an.daily_pnl.empty:
        pnl = an.daily_pnl.sum(axis=1)
        data["盈利次数"], data["亏损次数"] = m.profit_loss_counts(pnl)
        data["盈亏比"] = m.profit_loss_ratio(pnl)
    if an.ic_series is not None and len(an.ic_series.dropna()):
        from betalens.factor.stats import summarize_ic
        ic = summarize_ic(an.ic_series)
        data.update({"IC均值": ic.get("IC均值"), "ICIR": ic.get("ICIR"), "IC胜率": ic.get("胜率(IC>0)")})
    if an.bench_returns is not None:
        br = an.bench_returns.reindex(ret.index)
        bn = an.benchmark.dropna() if an.benchmark is not None else pd.Series(dtype=float)
        en = m.excess_nav(ret, br)
        data.update({"基准收益": m.total_return(bn) if len(bn) else np.nan,
            "基准年化收益": m.annualized_return(bn, ann) if len(bn) else np.nan,
            "基准波动率": m.annualized_volatility(br.dropna(), ann),
            "超额收益": m.total_return(en) if len(en) else np.nan,
            "超额年化收益": m.annualized_return(en, ann) if len(en) else np.nan,
            "超额波动率": m.annualized_volatility((ret - br).dropna(), ann),
            "超额最大回撤": m.max_drawdown(en) if len(en) else np.nan,
            "超额夏普比率": m.sharpe_ratio((ret - br).dropna(), rf, ann),
            "超额卡玛比率": m.calmar_ratio(en, ann) if len(en) else np.nan,
            "Beta": m.beta(ret, br), "Alpha": m.alpha(ret, br, rf, ann),
            "跟踪误差": m.tracking_error(ret, br, ann), "信息比率": m.information_ratio(ret, br, ann),
            "相对基准胜率": m.win_rate_vs_benchmark(ret, br)})
    return p.build_metrics(SimpleNamespace(an=SimpleNamespace(summary=lambda: data)), None)


def archive_summary(source):
    from betalens.experiments.catalog import summary_values
    doc = source.doc
    root = doc.get("factor_snapshot") or source.store.get_factor(doc["factor_id"])
    parameters = {**doc["config"].get("run", {}), **doc["parameters"]}
    has_nav = any(source.prefix + name in doc["tables"] for name in ("nav", "analysis/nav"))
    original = doc["metadata"].get("scope_metrics", {}).get(source.ref.scope, doc["metrics"])
    normalized = dict(original)
    values, _, basis = summary_values({**doc, "metrics": original,
        "metadata": {"scope_metrics": {"total": original}} if has_nav else {}})
    for key, label in (("ic", "IC均值"), ("ic_ir", "ICIR"), ("annual_return", "年化收益"),
                       ("sharpe", "夏普比率"), ("max_drawdown", "最大回撤"), ("total_return", "累计收益")):
        normalized.setdefault(label, values[key])
    metrics = p.build_metrics(SimpleNamespace(an=SimpleNamespace(summary=lambda: normalized)), None)
    if not has_nav:
        metrics = [{"label": k, "value": clean(v), "format": "percent" if k in p.PERCENT_METRICS else "number", "group": "raw"}
                   for k, v in original.items()]
    return {"schemaVersion": VERSION, "run": {"run_id": source.ref.identity, "status": "completed",
        "factor_class": root["category"], "name": root["name"], "started_at": doc["created_at"],
        "finished_at": doc["created_at"], "elapsed_seconds": 0, "error": None, "log_size": 0},
        "factor": {"class": root["category"], "name": root["name"], "parameters": parameters,
            "compute_kwargs": doc["config"].get("factor_spec", {}).get("compute_kwargs", {})},
        "metrics": metrics, "chartCatalog": chart_catalog(root.get("strategy_type", "cross_sectional")) if has_nav else [],
        "availability": {"raw": has_nav, "metric_basis": basis, "capture_error": doc.get("capture_error")},
        "calculationVersion": source.metadata.get("calculation_version"),
        "executionPolicy": source.metadata.get("execution_policy"),
        "downloads": {k: {"path": None, "exists": has_nav or k == "config"} for k in ("config", "dump", "report", "html")},
        "tables": {k: {"total": 0, "columns": []} for k in ("trades", "positions")}}


def build_resource(source, chart_id, date_from=None, date_to=None, width=1200, page=1, size=50, date=None):
    if chart_id not in CHARTS:
        raise KeyError(chart_id)
    started = time.perf_counter()
    result = {"schemaVersion": VERSION, "id": chart_id, "state": "ready", "columns": {}}
    if chart_id in ("nav", "dailyPnl"):
        field, label = ("nav", "nav") if chart_id == "nav" else ("daily_pnl_total", "pnl")
        series = source.read(field)
        if series is None and chart_id == "dailyPnl":
            frame = source.read("daily_pnl")
            series = frame.sum(axis=1) if frame is not None else None
        result.update(frame_resource(series.rename(label) if series is not None else None,
            date_from=date_from, date_to=date_to, width=width, sample=chart_id == "nav"))
    elif chart_id in ("groupNav", "groupFinal"):
        frame = source.chart_data.get("group_nav") if isinstance(source, MemorySource) else None
        if frame is None:
            frame = source.read("research_group_nav")
        if frame is None and not source.metadata.get("calculation_version"):
            from .metrics import group_nav
            values = source.read("factor_values")
            normalized = p._normalize_factor_values(values)
            groups = pd.to_numeric(normalized.get("group"), errors="coerce")
            count = int(groups.max()) if groups is not None and groups.notna().any() else 0
            frame = group_nav(source.read("cost_ret"), p._factor_values_for_group_nav(values, count), count)
        if chart_id == "groupFinal" and frame is not None and not frame.empty:
            last = frame.ffill().iloc[-1] - 1
            result["columns"] = {"group": list(map(str, last.index)), "cumulativeReturn": clean(last.to_numpy())}
        else:
            result.update(frame_resource(frame - 1 if frame is not None else None,
                date_from=date_from, date_to=date_to, width=width))
    elif chart_id == "annualTrade":
        from . import metrics as m
        cycles = source.read("trade_cycles")
        pairs = cycles.loc[cycles.status.eq("closed")] if cycles is not None else m.match_trade_pairs(
            source.read("rebalance_log"), source.read("synthetic_settlements"), source.read("daily_position_value"))
        frame = m.annual_trade_performance(pairs)
        result["columns"] = columns([{"year": str(int(r["year"])), "avgReturn": r["avg_return"],
            "winRate": r["win_rate"], "tradeCount": int(r["n_trades"])} for r in frame.to_dict("records")])
    elif chart_id.startswith("timing"):
        result.update(timing_resource(source, chart_id, date_from, date_to, width, page, size))
    elif chart_id == "profiling":
        result["profile"] = p.build_factor_profile_payload(source.read("factor_values"), date_from, date_to)
    elif chart_id == "holdings":
        bt = source.bt(("actual_weight", "weight"))
        weight = getattr(bt, "actual_weight", None)
        if weight is None or weight.empty:
            weight = getattr(bt, "weight", None)
        dates = sorted(set(weight.index.strftime("%Y-%m-%d"))) if weight is not None and not weight.empty else []
        selected = date if date in dates else (dates[-1] if dates else None)
        for key in ("actual_weight", "weight"):
            value = getattr(bt, key, None)
            if value is not None:
                setattr(bt, key, value.loc[value.index.strftime("%Y-%m-%d") == selected])
        with p.archived_names(source.names):
            rows = p._rebalance_holding_records(bt, source.read("factor_values"))
        result.update(dates=dates, date=selected, table=rows[(page - 1) * size:page * size], total=len(rows))
    elif chart_id == "diagnostics":
        result["tables"] = {name: p._json_records(source.read(field)) for name, field in (
            ("pitValidation", "pit_validation"), ("neutralizeStats", "neutralize_stats"),
            ("executionBlocks", "execution_blocks"), ("riskEvents", "risk_events"),
            ("delistEvents", "delist_events"), ("valuationAdjustments", "valuation_adjustments"))}
    if not result.get("columns") and not any(result.get(k) for k in ("profile", "table", "tables")):
        result["state"] = "unavailable"
    result["buildSeconds"] = round(time.perf_counter() - started, 6)
    return clean(result)


def timing_resource(source, chart_id, date_from, date_to, width, page, size):
    # Each panel reads only its dependencies. Rolling IC is never part of NAV.
    nav = p._numeric_series(source.read("nav"))
    if chart_id == "timingPnl":
        pnl = p._numeric_series(source.read("daily_pnl_total"))
        if pnl.empty:
            daily = source.read("daily_pnl")
            pnl = p._numeric_series(daily.sum(axis=1) if daily is not None else None)
        initial = 1.0 if source.read("daily_returns") is not None else None
        frame = pd.concat([pnl.rename("pnl"), p._drawdown_from_nav(nav, initial).rename("drawdown")], axis=1)
        return frame_resource(frame, date_from=date_from, date_to=date_to, width=width, sample=False)
    bt = source.bt(("daily_weight", "actual_weight", "weight", "daily_position_value", "daily_amount"))
    stock, _cash = p._timing_weight_frames(bt)
    primary = p._timing_primary_code(stock)
    position = stock.abs().sum(axis=1).sort_index() if not stock.empty else pd.Series(dtype=float)
    if chart_id == "timingPrediction":
        pred = p._timing_prediction_payload(source.read("factor_values"), nav, primary)
        labels = {"ic": "主预测周期 IC", "icir": "ICIR", "ic_win_rate": "IC胜率", "beta": "Beta", "beta_p": "Beta-P 值", "r2": "R²"}
        return {"columns": columns(pred["charts"]["predictionScatter"]),
                "metrics": [p._metric("prediction", label, pred["metrics"][key]) for key, label in labels.items()],
                "table": pred["charts"]["prediction"]}
    if chart_id == "timingForward":
        return {"columns": columns(p._timing_open_forward_returns(nav, position))}
    # Canonical trade-cycle accounting and visible trade/position metrics.
    for field in ("nav", "daily_returns", "daily_pnl_total", "trade_cycles", "rebalance_log", "daily_price", "cost_price"):
        value = source.read(field)
        if value is not None:
            setattr(bt, field, value)
    timing = p.build_timing_payload(bt, include_prediction=False, include_forward=False)
    if chart_id == "timingTrades":
        rows = timing["tables"]["tradeSegments"]
        return {"columns": columns(timing["charts"]["tradeReturns"]),
                "table": rows[(page - 1) * size:page * size], "total": len(rows)}
    rows = timing["charts"]["navPrice"]
    frame = pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()
    frame.index = pd.DatetimeIndex(frame.index)
    result = frame_resource(frame, date_from=date_from, date_to=date_to, width=width)
    markers = [row for row in timing["charts"]["tradeMarkers"]
               if (not date_from or row["date"] >= date_from) and (not date_to or row["date"] <= date_to)]
    return {**result, "markers": columns(markers),
            "metrics": [m for m in timing["metrics"] if m["group"] != "prediction"]}


def validate_dates(date_from=None, date_to=None, date=None):
    for value in (date_from, date_to, date):
        if value is not None:
            try:
                parsed = datetime.strptime(value, "%Y-%m-%d")
            except (ValueError, TypeError) as exc:
                raise ValueError("Dates must use YYYY-MM-DD") from exc
            if parsed.strftime("%Y-%m-%d") != value:
                raise ValueError("Dates must use YYYY-MM-DD")
    if date_from and date_to and date_from > date_to:
        raise ValueError("Start date must not follow end date")


def _worker(ref, chart_id, options):
    source = FileSource(ref)
    try:
        return encode(build_resource(source, chart_id, **options))
    finally:
        source.close()


class ResourceCache:
    """Byte-bounded LRU with per-key single flight; immutable encoded entries."""
    def __init__(self, max_bytes=256 * 1024**2):
        self.max_bytes, self.bytes = max_bytes, 0
        self.entries, self.pending, self.errors = OrderedDict(), {}, OrderedDict()
        self.lock = threading.RLock()
        self.pool = None
        self.closed = False

    def key(self, ref, chart_id, options):
        return (VERSION, ref, chart_id, tuple(sorted(options.items())))

    def put(self, key, body):
        with self.lock:
            old = self.entries.pop(key, None)
            self.bytes -= len(old) if old else 0
            if len(body) <= self.max_bytes:
                self.entries[key] = body; self.bytes += len(body)
            while self.bytes > self.max_bytes:
                _, removed = self.entries.popitem(last=False); self.bytes -= len(removed)

    def get(self, ref, chart_id, **options):
        if chart_id not in CHARTS:
            raise KeyError(chart_id)
        validate_dates(options.get("date_from"), options.get("date_to"), options.get("date"))
        key = self.key(ref, chart_id, options)
        with self.lock:
            if self.closed:
                raise RuntimeError("Chart cache is closed")
            if key in self.entries:
                self.entries.move_to_end(key)
                return self.entries[key]
            if key in self.errors:
                message, failed_at = self.errors[key]
                if time.monotonic() - failed_at < 1:
                    raise RuntimeError(message)
                del self.errors[key]
            if key not in self.pending:
                if len(self.pending) >= 32:
                    return None
                if self.pool is None:
                    self.pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
                future = self.pool.submit(_worker, ref, chart_id, options)
                self.pending[key] = future
                future.add_done_callback(lambda done: self._complete(key, done))
            return self.entries.get(key)

    def _complete(self, key, future):
        with self.lock:
            if self.closed or self.pending.get(key) is not future:
                return
            del self.pending[key]
            try:
                body = future.result()
                if len(body) > self.max_bytes:
                    raise ValueError("Resource exceeds cache budget; narrow the date range")
                self.put(key, body)
            except Exception as exc:
                self.errors[key] = (f"Chart {key[2]} failed: {exc}", time.monotonic())
                while len(self.errors) > 32:
                    self.errors.popitem(last=False)

    def invalidate(self, ref):
        with self.lock:
            for key in list(self.entries):
                if key[1] == ref:
                    self.bytes -= len(self.entries.pop(key))
            for key in list(self.errors):
                if key[1] == ref:
                    del self.errors[key]
            for key in list(self.pending):
                if key[1] == ref:
                    self.pending.pop(key).cancel()

    def close(self):
        with self.lock:
            self.closed = True
            pool = self.pool
            self.entries.clear(); self.pending.clear(); self.errors.clear(); self.bytes = 0
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)


def resource_response(body, request):
    from fastapi.responses import Response
    if body is None:
        return Response(encode({"state": "pending"}), status_code=202, media_type="application/json", headers={"Retry-After": "0.2"})
    tag = '"' + hashlib.sha256(body).hexdigest() + '"'
    headers = {"ETag": tag, "Cache-Control": "private, no-cache"}
    if request.headers.get("if-none-match") == tag:
        return Response(status_code=304, headers=headers)
    return Response(body, media_type="application/json", headers=headers)


def source_table_page(source, kind, *, page=1, size=50, query=None, filters=None, date_from=None, date_to=None):
    """Page presentation rows without preparing charts or materializing all rows."""
    from itertools import islice
    validate_dates(date_from, date_to)
    if kind == "trades":
        with p.archived_names(source.names):
            rows = p.build_trade_table(source.bt(("rebalance_log",)))
        rows = [r for r in rows if (not date_from or str(r.get("datetime", ""))[:10] >= date_from) and (not date_to or str(r.get("datetime", ""))[:10] <= date_to)]
        result = p.paginate_table(rows, page=page, size=size, query=query, filters=filters)
        result["columns"] = list(rows[0]) if rows else []
        return result
    if kind != "positions":
        raise KeyError(kind)
    bt = source.bt(("position", "equivalent_position", "daily_position_value", "daily_pnl", "daily_amount", "daily_raw_price", "cost_price"))
    for key, frame in list(vars(bt).items()):
        if isinstance(frame, (pd.Series, pd.DataFrame)) and isinstance(frame.index, pd.DatetimeIndex):
            mask = np.ones(len(frame), dtype=bool)
            if date_from:
                mask &= frame.index >= pd.Timestamp(date_from)
            if date_to:
                mask &= frame.index < pd.Timestamp(date_to) + pd.Timedelta(days=1)
            setattr(bt, key, frame.loc[mask])
    start, stop = (page - 1) * size, page * size
    with p.archived_names(source.names):
        records = p.iter_position_records(bt)
        if not query and not filters:
            frames = [getattr(bt, k, None) for k in ("position", "daily_position_value", "daily_pnl")]
            frames = [f for f in frames if f is not None and not f.empty]
            dates = sorted(set().union(*(set(f.index) for f in frames)))
            codes = sorted(set().union(*(set(f.columns) for f in frames)))
            position = getattr(bt, "position", None)
            total = int(position.reindex(index=dates, columns=codes).ne(0).to_numpy().sum()) if position is not None else len(dates) * len(codes)
            rows = list(islice(records, start, stop))
        else:
            rows, total = [], 0
            for row in records:
                if any(str(row.get(k, "")) != str(v) for k, v in (filters or {}).items()):
                    continue
                if query and query.lower() not in " ".join(str(v) for v in row.values()).lower():
                    continue
                if start <= total < stop:
                    rows.append(row)
                total += 1
    return {"rows": rows, "columns": list(rows[0]) if rows else [], "total": total,
            "page": page, "size": size, "pages": (total + size - 1) // size}
