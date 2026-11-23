"""Daily market observations retain business dates and source availability."""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from math import isnan

import numpy as np
import pandas as pd

from .contracts import available, local_time, timestamp, VersionConflictError
from .query import _codes, _query_fields
from .readers import get_reader, require_columns, MARKET_TABLES


def _subscription_identity(source):
    """Comparable local provenance, excluding passwords; not a cross-run cache key."""
    config = getattr(getattr(source, '_reader', None), 'config', None)
    backend = getattr(source, 'backend', None)
    if config is None or backend not in {'postgres', 'clickhouse'}:
        return None
    keys = ('host', 'port', 'dbname', 'schema', 'user') if backend == 'postgres' else ('url', 'database', 'user')
    return (source.sheet, backend, source.pit_policy, *(config.get(key) for key in keys))


def year_ranges(start_date, end_date):
    """Disjoint business-date windows, preserving the original inclusive range."""
    begin = local_time(timestamp(start_date)).date()
    end = local_time(timestamp(end_date)).date()
    while begin <= end:
        stop = min(end, begin.replace(month=12, day=31))
        yield begin, stop
        begin = stop + pd.Timedelta(days=1)
        begin = begin.date() if hasattr(begin, 'date') else begin


def market_windows(reader, table, codes, start_date, end_date, columns):
    """Combine bounded small CH requests without assuming event/trade dates match."""
    windows = list(year_ranges(start_date, end_date))
    if (len(windows) > 1 and reader.backend == "clickhouse" and table in MARKET_TABLES
            and codes is not None):
        days = (windows[-1][1] - windows[0][0]).days + 1
        if len(set(codes)) * days * len(set(columns)) <= 250_000:
            return [(windows[0][0], windows[-1][1])]
    return windows


def query_daily_market(source, table_name, codes=None, start_date=None, end_date=None,
                       metrics=("close",), *, as_of=None, filters=None) -> dict[str, pd.DataFrame]:
    """Return one trade-date by security panel per requested physical field."""
    reader = get_reader(source)
    metrics = [metrics] if isinstance(metrics, str) else list(dict.fromkeys(metrics))
    if not metrics:
        raise ValueError('metrics 至少需要一个物理价格字段')
    codes = _codes(codes)
    windows = [(start_date, end_date)]
    if start_date is not None and end_date is not None:
        projected = ["security_code", "event_date", "available_at", "availability_basis",
                     "data_quality_status", "trade_date", "asset_type", *metrics]
        windows = market_windows(reader, table_name, codes, start_date, end_date, projected)
        if not windows:
            raise ValueError("开始时间不能晚于结束时间")
    policy = getattr(source, "pit_policy", "research")
    fields, predicates = {}, []
    with reader.snapshot():
        require_columns(reader, table_name, {"trade_date": "date", "asset_type": "text"})
        for metric in metrics:
            expected, predicates = _query_fields(reader, table_name, metric, filters)
            fields.update(expected)
        fields.update(trade_date="date", asset_type="text")
        if codes is not None:
            predicates.append(("security_code", "IN", codes))
        pieces = []
        for lo, hi in windows:
            bounds = [("trade_date", operator, local_time(timestamp(value)).date())
                      for value, operator in ((lo, ">="), (hi, "<=")) if value is not None]
            pieces.append(_market_panels(reader.rows(table_name, list(fields), predicates + bounds),
                                         metrics, policy, as_of))
    if len(pieces) == 1:
        return pieces[0]
    result = {}
    for metric in metrics:
        panels = [part[metric] for part in pieces if not part[metric].empty]
        if not panels:
            result[metric] = pieces[0][metric]
            continue
        combined = pd.concat(panels).sort_index(axis=1)
        combined.attrs = {"pit_policy": policy, "availability_upper": {
            day: at for panel in panels for day, at in panel.attrs["availability_upper"].items()}}
        result[metric] = combined
    return result


def _market_panels(rows, metrics, policy, as_of):
    cutoff = timestamp(as_of) if as_of is not None else None

    @lru_cache(maxsize=8192)
    def eligibility(at, basis, quality):
        row = {"available_at": at, "availability_basis": basis, "data_quality_status": quality}
        return local_time(at) if available(row, cutoff, policy) else None

    seen, latest, codes = {}, {}, set()
    for row in rows:
        basis, quality = row["availability_basis"], row["data_quality_status"]
        at = eligibility(row["available_at"], basis, quality)
        if at is None:
            continue
        day, code = row["trade_date"], row["security_code"]
        values = tuple(float(row[m]) if row[m] is not None else np.nan for m in metrics)
        key = (day, code)
        identity = (at, row["asset_type"], basis, quality)
        if key in seen:
            old_identity, old_values = seen[key]
            if old_identity != identity or any(a != b and not (isnan(a) and isnan(b))
                                               for a, b in zip(old_values, values)):
                raise VersionConflictError(f"同一业务日期存在冲突行情: {(code, day)}")
            continue
        seen[key] = identity, values
        codes.add(code)
        if day not in latest or at > latest[day]:
            latest[day] = at

    days, codes = sorted(latest), sorted(codes)
    date_position = {day: i for i, day in enumerate(days)}
    code_position = {code: i for i, code in enumerate(codes)}
    values = np.full((len(metrics), len(days), len(codes)), np.nan)
    for (day, code), (_, row_values) in seen.items():
        values[:, date_position[day], code_position[code]] = row_values
    index = pd.DatetimeIndex(days, name="trade_date").normalize()
    columns = pd.Index(codes, name="code", dtype=object)
    upper = {day.isoformat(): latest[day].isoformat() for day in days}
    panels = {}
    for i, metric in enumerate(metrics):
        panel = pd.DataFrame(values[i], index=index, columns=columns)
        panel.attrs = {"availability_upper": upper.copy(), "pit_policy": policy}
        panels[metric] = panel
    return panels


def daily_wide(frame, metric):
    """Select a panel, or convert a legacy externally supplied long table."""
    if isinstance(frame, Mapping):
        return frame[metric]
    selected = frame.loc[frame["metric"].eq(metric)].copy()
    if selected.empty:
        return pd.DataFrame()
    wide = selected.pivot(index="trade_date", columns="code", values="value").sort_index()
    wide.index = pd.DatetimeIndex(wide.index).normalize()
    # Scalar metadata survives copies/JSON cache publication; no second value axis.
    upper = selected.groupby("trade_date")["available_at"].max()
    wide.attrs["availability_upper"] = {str(pd.Timestamp(d).date()): pd.Timestamp(t).isoformat() for d, t in upper.items()}
    return wide
