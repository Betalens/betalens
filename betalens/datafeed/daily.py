"""Daily market observations retain business dates and source availability."""
from __future__ import annotations

import pandas as pd

from .contracts import available, local_time, timestamp, VersionConflictError
from .query import _codes, _query_fields
from .readers import get_reader, require_columns, MARKET_TABLES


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
                       metrics=("close",), *, as_of=None, filters=None):
    reader = get_reader(source)
    metrics = [metrics] if isinstance(metrics, str) else list(dict.fromkeys(metrics))
    if not metrics:
        raise ValueError('metrics 至少需要一个物理价格字段')
    codes = _codes(codes)
    if start_date is not None and end_date is not None:
        projected = ["security_code", "event_date", "available_at", "availability_basis",
                     "data_quality_status", "trade_date", "asset_type", *metrics]
        windows = market_windows(reader, table_name, codes, start_date, end_date, projected)
        if len(windows) > 1:
            # PG keeps one REPEATABLE READ snapshot across bounded requests.
            # Each request stays below normal SQL/HTTP time and memory limits.
            with reader.snapshot():
                frames = [query_daily_market(source, table_name, codes, lo, hi, metrics,
                                             as_of=as_of, filters=filters) for lo, hi in windows]
            return pd.concat(frames, ignore_index=True).sort_values(['trade_date', 'code', 'metric']).reset_index(drop=True)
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
        for value, operator in ((start_date, ">="), (end_date, "<=")):
            if value is not None:
                predicates.append(("trade_date", operator, local_time(timestamp(value)).date()))
        rows = reader.rows(table_name, list(fields), predicates)
    result, seen = [], {}
    business_dates, available_times = {}, {}
    for row in rows:
        if not available(row, as_of, policy):
            continue
        day, at = row['trade_date'], row['available_at']
        if day not in business_dates:
            business_dates[day] = pd.Timestamp(day)
        if at not in available_times:
            if len(available_times) >= 1024:
                available_times.clear()
            available_times[at] = local_time(at)
        for metric in metrics:
            record = dict(code=row["security_code"], trade_date=business_dates[day],
                          metric=metric, value=float(row[metric]) if row[metric] is not None else float("nan"),
                          available_at=available_times[at], asset_type=row["asset_type"],
                          availability_basis=row["availability_basis"], data_quality_status=row["data_quality_status"],
                          pit_policy=policy)
            key = (record["code"], record["trade_date"], metric)
            if key in seen:
                old = seen[key]
                if any(not ((pd.isna(old[k]) and pd.isna(v)) or old[k] == v) for k, v in record.items()):
                    raise VersionConflictError("同一业务日期存在冲突行情: " + str(key))
                continue
            seen[key] = record
            result.append(record)
    columns = ["trade_date", "code", "metric", "value", "available_at", "asset_type",
               "availability_basis", "data_quality_status", "pit_policy"]
    return pd.DataFrame(result, columns=columns).sort_values(["trade_date", "code", "metric"]).reset_index(drop=True)


def daily_wide(frame, metric):
    selected = frame.loc[frame["metric"].eq(metric)].copy()
    if selected.empty:
        return pd.DataFrame()
    wide = selected.pivot(index="trade_date", columns="code", values="value").sort_index()
    wide.index = pd.DatetimeIndex(wide.index).normalize()
    # Scalar metadata survives copies/JSON cache publication; no second value axis.
    upper = selected.groupby("trade_date")["available_at"].max()
    wide.attrs["availability_upper"] = {str(pd.Timestamp(d).date()): pd.Timestamp(t).isoformat() for d, t in upper.items()}
    return wide
