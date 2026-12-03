"""Chronological, self-financing fractional accounts for research groups.

Prices are adjusted units, not broker shares. Reserved buy budgets are part of
cash; neither a pending sale nor its future proceeds can fund an earlier buy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


GROUP_VERSION = "group-v3-listing-pause-exit"


@dataclass
class ResearchExecutionContext:
    """Owned daily execution evidence and an explicit output audit collector.

    Without status evidence the calculation is quote-only. ``audit`` receives
    the ledger and fills; input frames and the main strategy are never mutated.
    """

    status: pd.DataFrame | None = None
    volume: pd.DataFrame | None = None
    lifecycles: dict = field(default_factory=dict)
    pit_policy: str = "research"
    end_time: pd.Timestamp | None = None
    audit: dict = field(default_factory=dict)
    open_prices: pd.DataFrame | None = None


def execution_factor_rows(factor_values, schedule, n_quantiles):
    """Return only finite, labeled rows with an executable rebalance target."""
    if factor_values is None or factor_values.empty or schedule is None or schedule.empty or n_quantiles < 1:
        return pd.DataFrame(columns=["signal_date", "code", "group", "target_ts"])

    def source(canonical, alias):
        name = alias if alias in factor_values else canonical
        return factor_values[name]

    dates = pd.DatetimeIndex(pd.to_datetime(source("signal_date", "信号日")))
    if dates.tz is not None:
        dates = dates.tz_convert("Asia/Shanghai").tz_localize(None)
    dates = dates.normalize()
    codes = source("code", "股票代码")
    groups = pd.to_numeric(source("group", "分组"), errors="coerce")
    if groups.min() == 0:
        groups = groups + 1

    valid_schedule = schedule.loc[schedule["valid"].fillna(False)]
    scheduled_dates = pd.DatetimeIndex(pd.to_datetime(valid_schedule["signal_date"]))
    if scheduled_dates.tz is not None:
        scheduled_dates = scheduled_dates.tz_convert("Asia/Shanghai").tz_localize(None)
    targets = dict(zip(scheduled_dates.normalize(), pd.to_datetime(valid_schedule["target_ts"])))

    valid = codes.notna().to_numpy()
    valid &= codes.astype("string").str.strip().ne("").fillna(False).to_numpy()
    valid_groups = groups.ge(1) & groups.le(n_quantiles)
    valid &= valid_groups.to_numpy(dtype=bool, na_value=False)
    valid &= dates.isin(targets)
    factor_column = next((name for name in ("因子值", "factor_value") if name in factor_values), None)
    if factor_column is not None:
        factor = pd.to_numeric(factor_values[factor_column], errors="coerce")
        valid &= np.isfinite(factor.to_numpy(dtype=float, na_value=np.nan))

    selected_dates = dates[valid]
    result = pd.DataFrame({
        "signal_date": selected_dates,
        "code": codes.loc[valid].astype(str).to_numpy(),
        "group": groups.loc[valid].astype(int).to_numpy(),
    })
    if result.empty:
        return pd.DataFrame(columns=["signal_date", "code", "group", "target_ts"])
    result["target_ts"] = result.signal_date.map(targets)
    return result


def _panel(frame, codes, name):
    result = frame.copy(deep=False)
    index = pd.DatetimeIndex(result.index)
    if index.tz is not None:
        index = index.tz_convert("Asia/Shanghai").tz_localize(None)
    index = index.normalize()
    if index.hasnans or index.has_duplicates or result.columns.has_duplicates:
        raise ValueError(name + ": 重复或无效的交易日/证券轴")
    result.index = index
    result = result.sort_index().reindex(columns=codes)
    values = result.to_numpy(dtype=float, na_value=np.nan)
    if name != "volume" and ((~np.isnan(values)) & (~np.isfinite(values) | (values <= 0))).any():
        raise ValueError(name + ": 价格必须为有限正数")
    return result


def calculate_groups(close_prices, execution_prices, factor_values, schedule, n_quantiles,
                     *, metric="close", price_time_map=None, execution_context=None):
    """Return NAV and coverage, retaining old holdings until dated execution.

    At a scheduled reset all previous holdings become exit orders. Tradable
    exits and initial cash fund equal cash tranches for the latest group. Later
    exits add tranches without rebalancing holdings already bought. A new reset
    supersedes outstanding buy budgets, but cannot release locked holdings.
    """
    context = execution_context if execution_context is not None else ResearchExecutionContext()
    policy = dict(calculation_version=GROUP_VERSION,
                  return_model="fractional_equal_cash_tranches_with_drift",
                  execution_basis="daily_status_volume" if context.status is not None else "quote_only",
                  suspension_valuation="last_observed_price", fees=0.0,
                  delist_policy="last_tradable_close" if context.status is not None else "none",
                  uses_hindsight=False)
    ledger_columns = ["datetime", "group", "cash", "position_value", "nav", "locked_value",
                      "reserved_cash", "pending_sell_count", "pending_buy_count", "stale_count"]
    log_columns = ["datetime", "group", "code", "side", "units", "price", "cash_change",
                   "target_ts", "reason"]
    if n_quantiles < 1 or factor_values is None or factor_values.empty or schedule.empty or close_prices.empty:
        context.audit.update(accounting=pd.DataFrame(columns=ledger_columns),
                             executions=pd.DataFrame(columns=log_columns), policy=policy)
        return pd.DataFrame(), pd.DataFrame()

    rows = execution_factor_rows(factor_values, schedule, n_quantiles)
    if rows.empty:
        context.audit.update(accounting=pd.DataFrame(columns=ledger_columns),
                             executions=pd.DataFrame(columns=log_columns), policy=policy)
        return pd.DataFrame(), pd.DataFrame()

    signal_days = pd.DatetimeIndex(rows.signal_date)
    row_codes = rows.code
    codes = pd.Index(row_codes.unique())
    positions = {code: i for i, code in enumerate(codes)}
    constituents = row_codes.groupby([signal_days, rows.group], sort=False).unique().to_dict()
    close = _panel(close_prices, codes, "close")
    execution = _panel(execution_prices, codes, "execution")
    days = close.index
    execution = execution.reindex(days)
    marks_today, fills_today = close.to_numpy(dtype=float), execution.to_numpy(dtype=float)
    clocks = {"open": "09:30", "close": "15:00", **(price_time_map or {})}
    if metric not in clocks:
        raise ValueError("请配置研究价格字段的 price_time_map: " + metric)

    def offset(value):
        return pd.Timedelta(value + ":00" if len(value) == 5 else value)

    execution_clock, close_clock = offset(clocks[metric]), offset(clocks["close"])
    open_clock = offset(clocks['open'])
    close_times = days + close_clock
    end = context.end_time if context.end_time is not None else close_times[-1]
    valid_schedule = schedule.loc[schedule.valid].sort_values("target_ts")
    targets = {}
    for row in valid_schedule.itertuples():
        at = pd.Timestamp(row.target_ts)
        if at in targets:
            raise ValueError("研究调仓时点重复")
        targets[at] = pd.Timestamp(row.signal_date).normalize()
    from betalens.backtest.listing_pause import exit_triggers
    listing_times = exit_triggers(
        context.status.attrs.get('listing_pause_events', []) if context.status is not None else [],
        codes, days, min(targets), end, open_clock)
    listing_blocked = np.zeros(len(codes), dtype=bool)
    open_frame = context.open_prices if context.open_prices is not None else (execution if metric == 'open' else None)
    opens = _panel(open_frame, codes, 'open').reindex(days).to_numpy(dtype=float) if open_frame is not None else None
    policy.update(listing_pause_exit='next_tradable_open', listing_pause_reentry='blocked_after_known_pause')
    status = None
    volume = None
    if context.status is not None:
        status = context.status.reindex(index=days, columns=codes).to_numpy(dtype=float, na_value=np.nan)
        if context.volume is None:
            raise ValueError("分组回测缺少成交量证据")
        volume = _panel(context.volume, codes, "volume").reindex(days).to_numpy(dtype=float)

    # Retrospective exits remain an explicitly disclosed policy, not a claim of
    # causal publication knowledge. All ordinary fills below use only today's data.
    exits, retirements = {}, {}
    if status is not None:
        for code, life in context.lifecycles.items():
            if code not in positions or not life.get("delist_date"):
                continue
            retired = pd.Timestamp(life["delist_date"]).normalize()
            if retired > end.normalize():
                continue
            if context.pit_policy == "strict":
                raise ValueError("last_tradable_close 使用事后退市信息，不能用于 strict 回测")
            policy["uses_hindsight"] = True
            j = positions[code]
            good = ((days < retired) & (status[:, j] == 1) & np.isfinite(marks_today[:, j])
                    & (volume[:, j] > 0))
            candidates = np.flatnonzero(good)
            if len(candidates):
                exits.setdefault(close_times[candidates[-1]], []).append(j)
            retirements.setdefault(retired + close_clock, []).append(j)

    shape = (n_quantiles, len(codes))
    units, reserved = np.zeros(shape), np.zeros(shape)
    pending_sell, desired = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    cash = np.ones(n_quantiles)
    marks = np.full(len(codes), np.nan)
    closed = np.zeros(len(codes), dtype=bool)
    active = False
    current_target = pd.NaT
    nav = np.full((len(days), n_quantiles), np.nan)
    ledger, logs, coverage = [], [], []

    def allocate(amount):
        counts = desired.sum(axis=1)
        per_code = np.divide(amount, counts, out=np.zeros_like(amount), where=counts > 0)
        reserved[:] += desired * per_code[:, None]

    def record(at, amounts, prices, side, reason):
        for group, code in zip(*np.nonzero(amounts > 0)):
            quantity = float(amounts[group, code])
            price = float(prices[code])
            logs.append((at, group + 1, str(codes[code]), side, quantity, price,
                         quantity * price * (1 if side == "sell" else -1), current_target, reason))

    def require_status(mask, day_index):
        if status is None:
            return
        missing = np.asarray(mask, dtype=bool) & ~np.isin(status[day_index], [-1, 0, 1])
        if missing.any():
            code = str(codes[np.flatnonzero(missing)[0]])
            raise ValueError("分组回测停牌覆盖缺口，已中止: " + code + " " + str(days[day_index].date()))

    target_by_day = {}
    for at in targets:
        target_by_day.setdefault(at.normalize(), []).append(at)
    for i, day in enumerate(days):
        day_close, day_execution = close_times[i], day + execution_clock
        events = sorted(set(target_by_day.get(day, ())) | {day_close, day_execution}
                        | ({day + open_clock} if listing_times else set())
                        | {at for at in listing_times.values() if at.normalize() == day})
        for at in events:
            if at > end:
                continue
            if at in targets:
                active = True
                current_target = at
                reserved.fill(0)
                pending_sell[:] = units > 0
                desired.fill(False)
                for group in range(n_quantiles):
                    members = constituents.get((targets[at], group + 1), ())
                    desired[group, [positions[code] for code in members]] = True
                for code, first in listing_times.items():
                    if at >= first:
                        desired[:, positions[code]] = False
                allocate(cash)
            if not active:
                continue
            newly_blocked = [positions[code] for code, first in listing_times.items()
                             if at >= first and not listing_blocked[positions[code]]]
            if newly_blocked:
                listing_blocked[newly_blocked] = True
                desired[:, newly_blocked] = False
                reserved[:, newly_blocked] = 0
                pending_sell[:, newly_blocked] = units[:, newly_blocked] > 0
                allocate(np.maximum(cash - reserved.sum(axis=1), 0))
            if listing_times and at == day + open_clock:
                exposed = listing_blocked & (units > 0).any(axis=0)
                require_status(exposed, i)
                eligible = exposed & ~closed
                if status is not None:
                    eligible &= status[i] == 1
                if eligible.any() and opens is None:
                    raise ValueError('暂停上市退出缺少真实开盘行情')
                if opens is not None:
                    prices = opens[i]
                    if status is not None and (eligible & ~np.isfinite(volume[i])).any():
                        raise ValueError('暂停上市退出缺少成交量证据')
                    eligible &= np.isfinite(prices)
                    if status is not None:
                        eligible &= volume[i] > 0
                    amounts = np.where(eligible, units, 0.)
                    proceeds = np.sum(amounts * np.nan_to_num(prices), axis=1)
                    record(at, amounts, prices, 'sell', 'listing_pause_exit')
                    units -= amounts
                    pending_sell[:, eligible] = False
                    marks[eligible] = prices[eligible]
                    cash += proceeds
                    allocate(proceeds)
            if at == day_close:
                prices = marks_today[i]
                fresh = np.isfinite(prices)
                marks[fresh] = prices[fresh]
                exposed = (units > 0).any(axis=0) | (reserved > 0).any(axis=0)
                require_status(exposed, i)
                for code in exits.get(at, ()):
                    sold = np.zeros(shape)
                    sold[:, code] = units[:, code]
                    proceeds = sold[:, code] * prices[code]
                    record(at, sold, prices, "sell", "last_tradable_close_hindsight")
                    units[:, code] = 0
                    pending_sell[:, code] = False
                    closed[code] = True
                    cash += proceeds
                    allocate(proceeds)
                for code in retirements.get(at, ()):
                    if (units[:, code] > 0).any():
                        lost = units[:, code].copy()
                        write_prices = marks.copy()
                        write_prices[code] = 0.0
                        amounts = np.zeros(shape)
                        amounts[:, code] = lost
                        record(at, amounts, write_prices, "write_down", "delist_write_down_zero")
                        units[:, code] = 0
                    pending_sell[:, code] = False
                    closed[code] = True
            if at == day_execution:
                prices = fills_today[i]
                fresh = np.isfinite(prices)
                marks[fresh] = prices[fresh]
                tradable = fresh & ~closed
                if status is not None:
                    exposed = pending_sell.any(axis=0) | (reserved > 0).any(axis=0)
                    require_status(exposed, i)
                    if (exposed & (status[i] == 1) & fresh & ~np.isfinite(volume[i])).any():
                        raise ValueError("分组回测正常交易日缺少成交量")
                    tradable &= (status[i] == 1) & (volume[i] > 0)
                # Listing-pause exits keep waiting for an observable opening;
                # a close-only quote must not silently change their fill clock.
                sold = np.where(pending_sell & tradable & ~listing_blocked, units, 0.0)
                proceeds = np.sum(sold * np.nan_to_num(prices), axis=1)
                record(at, sold, prices, "sell", "scheduled_or_delayed_exit")
                units -= sold
                pending_sell[:, tradable] = False
                cash += proceeds
                allocate(proceeds)
                budgets = np.where(tradable, reserved, 0.0)
                bought = np.divide(budgets, prices, out=np.zeros(shape), where=tradable[None, :])
                record(at, bought, prices, "buy", "latest_group_cash_tranche")
                units += bought
                cash -= budgets.sum(axis=1)
                reserved -= budgets
            if at == day_close:
                prices = marks_today[i]
                fresh = np.isfinite(prices)
                marks[fresh] = prices[fresh]
                exposed = (units > 0).any(axis=0) | (reserved > 0).any(axis=0)
                if status is not None and (exposed & (status[i] == 1) & ~fresh & ~closed).any():
                    code = codes[np.flatnonzero(exposed & (status[i] == 1) & ~fresh & ~closed)[0]]
                    raise ValueError("分组回测正常交易日缺少有效行情: " + str(code) + " " + str(day.date()))
                values = units * np.nan_to_num(marks)
                equity = cash + values.sum(axis=1)
                if (cash < -1e-10).any() or (reserved.sum(axis=1) > cash + 1e-10).any():
                    raise ValueError("分组回测资金守恒失败")
                nav[i] = equity
                for group in range(n_quantiles):
                    expected = int(desired[group].sum())
                    valid = int((desired[group] & fresh).sum())
                    locked = pending_sell[group] & (units[group] > 0)
                    stale = (units[group] > 0) & ~fresh
                    coverage.append((at, group + 1, expected, valid,
                                     valid / expected if expected else 1.0,
                                     int(locked.sum()), int(stale.sum())))
                    ledger.append((at, group + 1, float(cash[group]), float(values[group].sum()),
                                   float(equity[group]), float(values[group, locked].sum()),
                                   float(reserved[group].sum()), int(locked.sum()),
                                   int((reserved[group] > 0).sum()), int(stale.sum())))
    result = pd.DataFrame(nav, index=close_times, columns=[f"G{i + 1}" for i in range(n_quantiles)])
    result.attrs.update(policy)
    context.audit.update(accounting=pd.DataFrame(ledger, columns=ledger_columns),
                         executions=pd.DataFrame(logs, columns=log_columns), policy=policy)
    return result, pd.DataFrame(coverage, columns=["datetime", "group", "expected", "valid", "coverage",
                                                 "locked_count", "stale_count"])
