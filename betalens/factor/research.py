"""Research schedules and ideal group returns independent of strategy fills."""
from __future__ import annotations

import numpy as np
import pandas as pd


def local_time(value):
    ts = pd.Timestamp(value)
    return ts.tz_convert("Asia/Shanghai").tz_localize(None) if ts.tzinfo else ts


def align_daily_wides(wides, *, universe=None):
    days = pd.DatetimeIndex(sorted({local_time(t).normalize() for w in wides.values()
                                   if w is not None for t in w.index}))
    output = {}
    for name, wide in wides.items():
        if wide is None:
            output[name] = wide
            continue
        index = pd.DatetimeIndex([local_time(t).normalize() for t in wide.index])
        if index.has_duplicates or index.hasnans or wide.columns.has_duplicates:
            raise ValueError(f"{name}: 行情面板含重复或无效的交易日/证券轴")
        frame = wide.set_axis(index)
        columns = sorted(set(universe)) if universe is not None else frame.columns
        output[name] = frame.reindex(index=days, columns=columns)
        output[name].attrs = dict(wide.attrs)
        if "availability_upper" in wide.attrs:
            output[name].attrs["availability_upper"] = panel_availability(wide)
    return output


def panel_availability(wide):
    """Only dates that belong to this panel can affect a consumer's schedule."""
    upper = wide.attrs.get("availability_upper", {})
    if not upper:
        return {}
    index = pd.DatetimeIndex(wide.index)
    if index.tz is not None:
        index = index.tz_convert("Asia/Shanghai")
    days = set(index.date)
    return {day: at for day, at in upper.items() if local_time(day).date() in days}


def build_rebalance_schedule(signal_dates, rebalance_dates, *, wides=None):
    if len(signal_dates) != len(rebalance_dates):
        raise ValueError("信号日与调仓日必须逐项对应")
    availability = []
    for wide in (wides or {}).values():
        if wide is None:
            continue
        availability.extend((local_time(d).normalize(), local_time(t))
                            for d, t in panel_availability(wide).items())
    upper_by_day = {}
    for day, at in sorted(availability):
        upper_by_day[day] = max(upper_by_day.get(day, at), at)
    availability_days = pd.DatetimeIndex(sorted(upper_by_day))
    prefix, latest = [], None
    for day in availability_days:
        latest = max(latest, upper_by_day[day]) if latest is not None else upper_by_day[day]
        prefix.append(latest)
    rows = []
    for signal, rebalance in zip(signal_dates, rebalance_dates):
        day = local_time(signal).normalize()
        target = local_time(rebalance).normalize() + pd.Timedelta(minutes=10)
        position = availability_days.searchsorted(day, side='right') - 1
        signal_ts = prefix[position] if position >= 0 else day + pd.Timedelta(hours=15)
        rows.append(dict(signal_date=day, signal_ts=signal_ts, target_ts=target,
                         valid=signal_ts <= target,
                         reason="" if signal_ts <= target else "signal_available_after_target"))
    result = pd.DataFrame(rows, columns=["signal_date", "signal_ts", "target_ts", "valid", "reason"])
    if result.empty:
        result["forward_end_ts"] = pd.Series(dtype="datetime64[ns]")
        return result
    result = result.sort_values("target_ts").reset_index(drop=True)
    if result.signal_date.duplicated().any() or result.target_ts.duplicated().any():
        raise ValueError("研究调仓映射存在重复信号日或目标时点")
    result["forward_end_ts"] = result.target_ts.shift(-1)
    return result


def weights_on_schedule(weights, schedule):
    if weights is None or weights.empty or schedule.empty:
        return weights.iloc[:0].copy() if weights is not None else pd.DataFrame()
    mapping = schedule[schedule.valid].set_index("signal_date").target_ts
    days = pd.DatetimeIndex([local_time(t).normalize() for t in weights.index])
    keep = days.isin(mapping.index)
    result = weights.loc[keep].copy()
    result.index = pd.DatetimeIndex([mapping.loc[d] for d in days[keep]])
    return result.sort_index()


def annotate_factor_values(values, schedule):
    if values is None or values.empty:
        return values
    result = values.drop(columns=[c for c in schedule.columns if c != 'signal_date'], errors='ignore').copy()
    key = next(key for key in ("信号日", "signal_date", "input_ts", "date") if key in result)
    result["signal_date"] = pd.to_datetime(result[key]).map(lambda t: local_time(t).normalize())
    return result.merge(schedule, on="signal_date", how="left", validate="many_to_one")


def _execution_series(prices, code, metric, price_time_map=None):
    if code not in prices:
        return pd.Series(dtype=float)
    clock = {"open": "09:30", "close": "15:00", **(price_time_map or {})}.get(metric)
    if clock is None:
        raise ValueError("请配置研究价格字段的 price_time_map: " + metric)
    offset = pd.Timedelta(clock + ":00" if len(clock) == 5 else clock)
    values = pd.to_numeric(prices[code], errors="coerce").copy()
    index = pd.DatetimeIndex(values.index)
    if index.tz is not None:
        index = index.tz_convert('Asia/Shanghai').tz_localize(None)
    values.index = index.normalize() + offset
    return values.sort_index().dropna()


def _forward_observations(prices, schedule, metric, price_time_map):
    schedule = schedule.reset_index(drop=True)
    targets = pd.DatetimeIndex(schedule.target_ts)
    ends = pd.DatetimeIndex(schedule.forward_end_ts)
    requested = schedule.valid.to_numpy(dtype=bool) & ends.notna()
    for code in prices:
        if code == "cash":
            continue
        series = _execution_series(prices, code, metric, price_time_map)
        frame = pd.DataFrame({'signal_date': schedule.signal_date, 'code': str(code),
            'start_ts': pd.NaT, 'end_ts': pd.NaT, 'return': np.nan, 'valid': False,
            'reason': np.where(schedule.valid, 'missing_next_target', schedule.reason)})
        start_locs, end_locs = series.index.searchsorted(targets), series.index.searchsorted(ends)
        frame.loc[requested, 'reason'] = 'missing_price'
        covered = requested & (start_locs < len(series)) & (end_locs < len(series))
        positions = np.flatnonzero(covered)
        start_locs, end_locs = start_locs[covered], end_locs[covered]
        chronological = (series.index[start_locs] < ends[covered]) & (end_locs > start_locs)
        frame.loc[positions, 'reason'] = 'superseded_or_nonpositive_interval'
        positions, start_locs, end_locs = positions[chronological], start_locs[chronological], end_locs[chronological]
        start_values, end_values = series.to_numpy()[start_locs], series.to_numpy()[end_locs]
        positive = np.isfinite(start_values) & np.isfinite(end_values) & (start_values > 0) & (end_values > 0)
        frame.loc[positions, 'reason'] = 'invalid_price'
        valid_positions = positions[positive]
        frame.loc[valid_positions, 'start_ts'] = series.index[start_locs[positive]]
        frame.loc[valid_positions, 'end_ts'] = series.index[end_locs[positive]]
        frame.loc[valid_positions, 'return'] = end_values[positive] / start_values[positive] - 1
        frame.loc[valid_positions, 'valid'] = True
        frame.loc[valid_positions, 'reason'] = ''
        yield str(code), frame


def build_forward_returns(prices, schedule, *, metric="close", price_time_map=None):
    frames = [frame for _, frame in _forward_observations(prices, schedule, metric, price_time_map)]
    columns = ["signal_date", "code", "start_ts", "end_ts", "return", "valid", "reason"]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def forward_return_matrix(prices, schedule, *, metric="close", price_time_map=None):
    """Compact period-by-code returns for mining; share matching and validity rules."""
    return pd.DataFrame({code: frame['return'] for code, frame in
        _forward_observations(prices, schedule, metric, price_time_map)}, index=pd.RangeIndex(len(schedule)))


def ideal_group_nav(close_prices, execution_prices, factor_values, schedule, n_quantiles,
                    *, metric="close", price_time_map=None, execution_context=None):
    """Dated fractional group accounts; pending sales cannot fund earlier buys.

    ``execution_context`` supplies daily status/volume evidence and collects an
    independent ledger. Pure-price calls remain explicitly quote-only.
    """
    from .group_accounting import calculate_groups
    return calculate_groups(close_prices, execution_prices, factor_values, schedule, n_quantiles,
                            metric=metric, price_time_map=price_time_map,
                            execution_context=execution_context)


class _MarketInputs:
    """Owned, unmasked panels from one explicit market request in the current run."""

    def __init__(self, panels, identity, codes, start, end):
        self.panels = {field: panel.copy() for field, panel in panels.items()}
        self.identity, self.codes = identity, frozenset(codes)
        self.start, self.end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()


def _capture_research_inputs(panels, *, table_name, codes, start, end, filters=None):
    # attach_research's legacy query is unfiltered post-adjusted data. Filtered
    # factor inputs cannot prove equivalent coverage, even when every value exists.
    if table_name != 'market_daily_post_adjusted' or filters:
        return None
    useful = {field: panel for field, panel in panels.items() if field in {'open', 'close'}}
    if not useful or any(panel.attrs.get('pit_policy') not in {'research', 'strict'} for panel in useful.values()):
        return None
    from types import SimpleNamespace
    from betalens.datafeed.config import load_subscription_config
    from betalens.datafeed.daily import _subscription_identity
    config = load_subscription_config()
    source = SimpleNamespace(sheet=table_name, backend=config['backend'], pit_policy=config['pit_policy'],
                             _reader=SimpleNamespace(config=config))
    if any(panel.attrs.get('pit_policy') != source.pit_policy for panel in useful.values()):
        return None
    return _MarketInputs(useful, _subscription_identity(source), codes, start, end)


def capture_research_inputs(panels, *, table_name, codes, start, end, filters=None):
    """Own an input snapshot for ``attach_research``; incompatible inputs return None."""
    return _capture_research_inputs(panels, table_name=table_name, codes=codes,
                                    start=start, end=end, filters=filters)


def _research_prices(bt, codes, start, end, metric, market_inputs, *, include_volume=False):
    from betalens.datafeed import Datafeed
    from betalens.datafeed.daily import _subscription_identity
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    fields = list(dict.fromkeys([metric, 'close'] + (['volume', 'open'] if include_volume else [])))
    blocks, pending = {field: [] for field in fields}, {}
    audit = {field: dict(input_columns=0, execution_columns=0, queried_columns=0) for field in fields}
    queried_codes = {field: set() for field in fields}
    query_windows = []

    def request(field, wanted, lo, hi, frames):
        if wanted and lo <= hi:
            pending.setdefault((tuple(wanted), lo, hi), []).append((field, frames))
            queried_codes[field].update(wanted)

    db = Datafeed('market_daily_post_adjusted')
    try:
        identity = _subscription_identity(db)
        for field in fields:
            wanted = list(codes)
            if (identity is not None and isinstance(market_inputs, _MarketInputs)
                    and market_inputs.identity == identity and market_inputs.start <= start
                    and market_inputs.end >= end and field in market_inputs.panels):
                matched = [code for code in wanted if code in market_inputs.codes]
                if matched:
                    panel = market_inputs.panels[field].loc[start:end].reindex(columns=matched)
                    blocks[field].append([panel])
                    audit[field]['input_columns'] = len(matched)
                wanted = [code for code in wanted if code not in market_inputs.codes]
            # Validated execution bars prove coverage for their exact request,
            # including securities with no returned rows. Research can start
            # before the first valid trade; query only the uncovered date edges.
            coverage = getattr(bt, '_research_price_coverage', None)
            bars = getattr(bt, 'market_bars', None)
            if (wanted and identity is not None and getattr(bt, '_research_price_source', None) == identity
                    and coverage and coverage[0] <= end and coverage[1] >= start
                    and isinstance(bars, pd.DataFrame) and field in bars):
                lo, hi = max(start, coverage[0]), min(end, coverage[1])
                covered = set(coverage[2])
                matched = [code for code in wanted if code in covered]
                if matched:
                    observed = bars.loc[bars.code.isin(matched) & bars.trade_date.between(lo, hi),
                                        ['trade_date', 'code', field]]
                    panel = observed.pivot(index='trade_date', columns='code', values=field)
                    frames = [panel.reindex(columns=matched)]
                    blocks[field].append(frames)
                    audit[field]['execution_columns'] = len(matched)
                    request(field, matched, start, lo - pd.Timedelta(days=1), frames)
                    request(field, matched, hi + pd.Timedelta(days=1), end, frames)
                wanted = [code for code in wanted if code not in covered]
            if wanted:
                frames = []
                blocks[field].append(frames)
                request(field, wanted, start, end, frames)
        for (wanted, lo, hi), destinations in pending.items():
            metrics = list(dict.fromkeys(field for field, _ in destinations))
            queried = db.query_daily_market(list(wanted), lo.date(), hi.date(), metrics=metrics)
            query_windows.append(dict(codes=len(wanted), start=str(lo.date()), end=str(hi.date()), metrics=metrics))
            for field, frames in destinations:
                frames.append(queried[field].reindex(columns=wanted))
    finally:
        db.close()
    for field in fields:
        audit[field]['queried_columns'] = len(queried_codes[field])
    bt.research_price_reuse, bt.research_price_queries = audit, query_windows
    # A block owns disjoint date intervals for one set of columns. Joining
    # blocks never fills a missing price or chooses between overlapping values.
    return {field: pd.concat([pd.concat(frames).sort_index() for frames in groups], axis=1)
            .sort_index().reindex(columns=codes) if groups else
            pd.DataFrame(columns=codes, index=pd.DatetimeIndex([]))
            for field, groups in blocks.items()}


def attach_research(bt, factor_values, schedule, n_quantiles=0, *, metric="close", price_time_map=None,
                    market_inputs=None):
    """Attach research outputs, optionally reusing an owned, unmasked input snapshot."""
    code_col = "股票代码" if "股票代码" in factor_values else "code"
    codes = factor_values[code_col].dropna().astype(str).unique().tolist()
    status_codes, first_entry_dates = codes, None
    if n_quantiles > 0:
        from .group_accounting import execution_factor_rows
        rows = execution_factor_rows(factor_values, schedule, n_quantiles)
        status_codes = rows.code.drop_duplicates().tolist()
        first_entry_dates = {
            code: min(local_time(at).normalize() for at in targets)
            for code, targets in rows.groupby("code", sort=False).target_ts
        }
    execution = close = pd.DataFrame(index=pd.DatetimeIndex([]), columns=codes, dtype=float)
    if codes and not schedule.empty:
        start, end = schedule.target_ts.min().date(), bt.end.date()
        if start <= end:
            raw = _research_prices(bt, codes, start, end, metric, market_inputs, include_volume=n_quantiles > 0 and hasattr(bt, "calculation_version"))
            execution = raw[metric].reindex(columns=codes)
            close = raw["close"].reindex(columns=codes)
            if getattr(bt, "trade_days", None) is not None:
                sessions = pd.DatetimeIndex(bt.trade_days).normalize().rename(close.index.name)
                sessions = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= pd.Timestamp(end))]
                close = close.reindex(index=sessions)
    context = (_research_execution_context(bt, status_codes, close.index, raw.get("volume"),
                                           first_entry_dates=first_entry_dates)
               if n_quantiles > 0 and not close.empty else None)
    if context is not None:
        context.open_prices = raw.get('open')
    bt.research_schedule = schedule.copy()
    bt.research_forward_returns = build_forward_returns(execution, schedule, metric=metric, price_time_map=price_time_map)
    bt.factor_values = annotate_factor_values(factor_values, schedule)
    bt.research_group_nav, bt.research_group_coverage = ideal_group_nav(close, execution, factor_values, schedule, n_quantiles, metric=metric, price_time_map=price_time_map, execution_context=context)
    if context is not None:
        bt.research_group_accounting = context.audit["accounting"]
        bt.research_group_executions = context.audit["executions"]
        bt.research_group_policy = context.audit["policy"]
    return bt.factor_values


def _research_execution_context(bt, codes, days, volume, *, first_entry_dates=None):
    """Reuse execution evidence only from each security's first eligible entry."""
    from .group_accounting import ResearchExecutionContext
    context = ResearchExecutionContext(volume=volume, end_time=bt.end if hasattr(bt, "calculation_version") else None)
    if not hasattr(bt, "calculation_version"):
        return context  # Legacy, price-only consumers make no tradability claim.
    days = pd.DatetimeIndex([local_time(day).normalize() for day in days])
    starts = {
        code: local_time(first_entry_dates[code]).normalize()
        if first_entry_dates and code in first_entry_dates else (days[0] if len(days) else pd.NaT)
        for code in codes
    }
    existing = getattr(bt, "_status_daily", None)
    status = pd.DataFrame(pd.NA, index=days, columns=codes, dtype="Int8")
    lifecycles = {}
    listing_pauses = {}
    def collect_pauses(frame):
        from betalens.datafeed.contracts import digest
        for event in frame.attrs.get('listing_pause_events', []):
            if event.get('code') in codes:
                listing_pauses[digest(event)] = event
    if isinstance(existing, pd.DataFrame):
        collect_pauses(existing)
        existing_days = pd.DatetimeIndex([local_time(day).normalize() for day in existing.index])
        existing = existing.set_axis(existing_days)
        shared_codes = status.columns.intersection(existing.columns)
        for code in shared_codes:
            eligible_days = days[days >= starts[code]]
            shared_days = eligible_days.intersection(existing.index)
            if len(shared_days):
                status.loc[shared_days, code] = existing.loc[shared_days, code]
        known_lifecycles = existing.attrs.get("suspension_lifecycle", {})
        lifecycles.update({code: life for code, life in known_lifecycles.items() if code in status.columns})
    pending = {}
    for code in codes:
        eligible_days = days[days >= starts[code]]
        missing = tuple(eligible_days[status.loc[eligible_days, code].isna()])
        if missing:
            pending.setdefault(missing, []).append(code)
    if pending:
        from betalens.datafeed import Datafeed
        db = Datafeed(getattr(bt, "trade_status_table", "stock_suspension_intervals_versions"))
        try:
            for missing, wanted in pending.items():
                extra = db.query_trade_status_matrix(wanted, list(missing), granularity="day")
                collect_pauses(extra)
                status.loc[list(missing), wanted] = extra.reindex(index=list(missing), columns=wanted)
                extra_lifecycles = extra.attrs.get("suspension_lifecycle", {})
                lifecycles.update({code: life for code, life in extra_lifecycles.items() if code in wanted})
        finally:
            db.close()
    status.attrs['listing_pause_events'] = list(listing_pauses.values())
    context.status, context.lifecycles = status, lifecycles
    context.pit_policy = getattr(bt, "data_sources", {}).get("pit_policy", "research")
    bt.research_status_reuse = dict(reused_columns=0 if existing is None else len(set(codes) & set(existing.columns)),
                                   query_batches=len(pending), queried_columns=sum(map(len, pending.values())))
    return context
