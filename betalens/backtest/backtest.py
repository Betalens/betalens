"""Target-weight backtesting with drift, paired prices and close-observed risk."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from datetime import date, datetime
import json
import re
import warnings

import numpy as np
import pandas as pd

from betalens.datafeed import Datafeed
from .execution import round_order, share_rule
from .risk import RiskConfig, RiskManager


class BacktestDataError(ValueError):
    """A backtest cannot satisfy its input/data contract."""


class DateMismatchError(BacktestDataError):
    pass


class CodeMismatchError(BacktestDataError):
    pass


def _local(value):
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise BacktestDataError("时间不能为空")
    return ts.tz_convert("Asia/Shanghai").tz_localize(None) if ts.tzinfo else ts


def _end_time(value):
    ts = _local(value)
    if (isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value)) or (
        isinstance(value, date) and not isinstance(value, (datetime, pd.Timestamp))
    ):
        return ts.normalize() + pd.Timedelta(hours=15)
    return ts


def validate_weight_input(weight):
    if not isinstance(weight, pd.DataFrame) or weight.empty:
        raise BacktestDataError("weight 必须是非空 DataFrame")
    if weight.columns.has_duplicates or any(not isinstance(c, str) for c in weight):
        raise BacktestDataError("weight 列名必须是唯一的证券代码字符串")
    if pd.api.types.is_numeric_dtype(weight.index):
        raise BacktestDataError("weight.index 必须为带日期时间的索引，不能为数字")
    try:
        values = weight.to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise BacktestDataError("weight 必须包含数值权重") from exc
    if not np.isfinite(values).all():
        raise BacktestDataError("weight 不允许 NaN 或 Inf")


class BacktestBase:
    """Execute dated targets; carry holdings between targets without rebalancing.

    ``daily_weight`` is the post-fee closing weight path. ``actual_weight`` is
    the post-execution snapshot path. ``position`` is explicitly an equivalent
    reinvested share count, not a broker share ledger.
    """

    calculation_version = "backtest-v3.1-listing-pause-exit"

    def __init__(self, weight, symbol, amount, ftc=0.0, ptc=0.0, verbose=True,
                 metric="close", table_name="market_daily_post_adjusted",
                 check_trade_status=True, trade_status_mode="to_cash",
                 trade_status_table="stock_suspension_intervals_versions", *,
                 end_date=None, price_time_map=None, risk=None, **removed):
        if removed:
            raise BacktestDataError(
                f"已移除的/未知回测参数: {', '.join(sorted(removed))}；"
                "删除 time_tolerance、preloaded_*、lot_size；数量规则改为按股票板块确定"
            )
        validate_weight_input(weight)
        self.weight = weight.astype(float).copy()
        try:
            self.weight.index = pd.DatetimeIndex([_local(ts) for ts in weight.index])
        except (ValueError, TypeError) as exc:
            raise BacktestDataError("weight.index 必须能转换为时间戳") from exc
        if self.weight.index.has_duplicates:
            raise BacktestDataError("weight 时间戳不能重复")
        self.weight = self.weight.sort_index()
        self.codes = [c for c in self.weight if c != "cash"]
        self.active_codes = [c for c in self.codes if self.weight[c].ne(0).any()]
        self.initial_amount = float(amount)
        self.ftc, self.ptc = float(ftc), float(ptc)
        if not np.isfinite(self.initial_amount) or self.initial_amount <= 0:
            raise BacktestDataError("amount 必须为有限正数")
        if not all(np.isfinite(x) and x >= 0 for x in (self.ftc, self.ptc)):
            raise BacktestDataError("ftc、ptc 必须为有限非负数")
        self.symbol, self.metric, self.table_name = symbol, metric, table_name
        self.verbose = verbose
        self.check_trade_status, self.trade_status_mode = check_trade_status, trade_status_mode
        self.trade_status_table = trade_status_table
        if trade_status_mode not in {"to_cash", "hold", "redistribute", "as_normal", "report_only"}:
            raise BacktestDataError("无效 trade_status_mode: " + str(trade_status_mode))
        if trade_status_mode != "to_cash":
            warnings.warn("trade_status_mode 已弃用；停牌日统一禁止买卖并保留待成交目标", DeprecationWarning, stacklevel=2)
        self.risk_config = RiskConfig.parse(risk)
        self._risk = RiskManager(self.risk_config)
        self.price_time_map = {"open": "09:30", "close": "15:00", **(price_time_map or {})}
        self._clocks = {}
        for name, clock in self.price_time_map.items():
            if not isinstance(name, str) or not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
                raise BacktestDataError("价格字段必须使用数据库物理字段名")
            if not isinstance(clock, str) or not re.fullmatch(r"\d{2}:\d{2}(?::\d{2})?", clock):
                raise BacktestDataError("price_time_map 时点必须为 HH:MM[:SS]")
            try:
                parsed = datetime.strptime(clock, "%H:%M:%S" if len(clock) == 8 else "%H:%M")
            except ValueError as exc:
                raise BacktestDataError("无效价格时点: " + clock) from exc
            self._clocks[name] = pd.Timedelta(hours=parsed.hour, minutes=parsed.minute, seconds=parsed.second)
        self._metrics = list(dict.fromkeys([metric, "close"] + (["open"] if check_trade_status else []) + ([self.risk_config.execution_metric] if self.risk_config.enabled else [])))
        if any(m not in self._clocks for m in self._metrics):
            raise BacktestDataError("未定义价格字段时点；请在 price_time_map 中显式配置")
        self.start = self.weight.index[0]
        self._explicit_end = _end_time(end_date) if end_date is not None else None
        if self._explicit_end is not None and self._explicit_end < self.start:
            raise DateMismatchError("end_date 不能早于首个目标时间")
        self.data_sources = {"prices": "database", "trade_status": "database" if check_trade_status else "disabled"}
        self._load_data()
        self.get_trade_status()
        self._run()

    def get_trade_status(self):
        from .tradability import prepare
        prepare(self, Datafeed, BacktestDataError)
        return self.trade_status

    def _load_data(self):
        db = Datafeed(self.table_name)
        try:
            self.data_sources["pit_policy"] = getattr(db, "pit_policy", "research")
            self.market_bars = db.query_backtest_bars(self.codes, self.start.normalize(), self._explicit_end, self._metrics) if self.codes else pd.DataFrame()
            self._validate_bars()
            self._quote_times = {c: [] for c in self.active_codes}
            if not self.market_bars.empty:
                quoted = self.market_bars.loc[self.market_bars[self.metric].notna() & self.market_bars.code.isin(self.active_codes)]
                for code, group in quoted.groupby('code', sort=False):
                    self._quote_times[code] = (group.trade_date + self._clocks[self.metric]).tolist()
            if self._explicit_end is None:
                candidates = [self.weight.index[-1].normalize() + self._clocks["close"]]
                for code in self.active_codes:
                    future = [t for t in self._quote_times[code] if t >= self.weight.index[-1]]
                    if future:
                        candidates.append(max(future[0], future[0].normalize() + self._clocks["close"]))
                self.end = max(candidates)
            else:
                self.end = self._explicit_end
            self.trade_days = pd.DatetimeIndex(db.query_backtest_calendar(self.start.normalize(), self.end.normalize())).normalize().sort_values().unique()
            from betalens.datafeed.daily import _subscription_identity
            self._research_price_source = _subscription_identity(db)
            self._research_price_coverage = (self.start.normalize(), self.end.normalize(), tuple(self.codes))
        finally:
            db.close()
        self._markets = dict(zip(self.market_bars.code, self.market_bars.market)) if not self.market_bars.empty else {}
        self.price_audit = self.market_bars.copy()

    def _validate_bars(self):
        if not self.codes and self.market_bars.empty:
            return
        required = {"code", "trade_date", "market", "adjustment_factor"}
        required.update(key for m in self._metrics for key in (m, "raw_" + m))
        if not required.issubset(self.market_bars.columns):
            raise BacktestDataError(f"成对行情缺少字段: {sorted(required - set(self.market_bars.columns))}")
        self.market_bars = self.market_bars.copy()
        dates = self.market_bars['trade_date']
        if pd.api.types.is_datetime64_any_dtype(dates.dtype):
            if dates.dt.tz is not None:
                dates = dates.dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
            self.market_bars['trade_date'] = dates.dt.normalize()
        else:
            self.market_bars['trade_date'] = dates.map(lambda t: _local(t).normalize())
        if self.market_bars.duplicated(["code", "trade_date"]).any():
            raise BacktestDataError("行情存在重复的证券交易日")
        self.market_bars = self.market_bars.sort_values(["trade_date", "code"])
        factors = self.market_bars.adjustment_factor.to_numpy(dtype=float)
        if not (np.isfinite(factors) & (factors > 0)).all():
            raise BacktestDataError("复权因子必须为有限正数")
        for metric in self._metrics:
            adjusted = self.market_bars[metric].to_numpy(dtype=float)
            raw = self.market_bars['raw_' + metric].to_numpy(dtype=float)
            absent = np.isnan(adjusted) & np.isnan(raw)
            valid = np.isfinite(adjusted) & np.isfinite(raw) & (adjusted > 0) & (raw > 0)
            if not (absent | valid).all():
                raise BacktestDataError("原始与后复权行情必须为成对的有限正数")
            with np.errstate(over='ignore', invalid='ignore'):
                consistent = np.isclose(adjusted, raw * factors, rtol=1e-8, atol=1e-10)
            if not (absent | consistent).all():
                raise BacktestDataError("原始价、后复权价和复权因子不一致")

    def _new_order(self, code, ts, weight, metric, source="strategy", event_id=None, cash_weight=0.0):
        order = dict(order_id=len(self._order_rows) + 1, code=code, target_ts=ts,
                     target_weight=float(weight), metric=metric, source=source,
                     risk_event_id=event_id, cash_weight=cash_weight, status="pending",
                     execution_ts=None)
        self._order_rows.append(order)
        return order

    def _mark(self, code, quote):
        adjusted, raw, factor = quote
        old_price = self._marks[code]
        if old_price > 0:
            before = self._values[code]
            self._values[code] *= adjusted / old_price
            self._pnl[code] += self._values[code] - before
        self._marks[code], self._raw_marks[code], self._factors[code] = adjusted, raw, factor

    def _equity(self):
        return self._cash + sum(self._values.values())

    def _fee(self, quantity, raw):
        return self.ftc + self.ptc * abs(quantity) * raw if quantity else 0.0

    def _execute(self, code, order, quote, quantity, fraction, ts):
        adjusted, raw, factor = quote
        before = self._values[code]
        before_shares = before / raw
        fee = self._fee(quantity, raw)
        transferred = (quantity + fraction) * raw
        self._values[code] += transferred
        if abs(self._values[code]) < 1e-7:
            self._values[code] = 0.0
        self._cash -= transferred + fee
        self._pnl[code] -= fee
        self._fees[code] += fee
        if fraction:
            self._settlement_rows.append(dict(datetime=ts, code=code, shares=fraction,
                price=raw, cash_change=-fraction * raw, source=order["source"],
                order_id=order["order_id"], adjustment_factor=factor,
                adjusted_units=fraction / factor, adjusted_price=adjusted,
                risk_event_id=order["risk_event_id"], reason="synthetic_fraction_redemption"))
        if quantity:
            self._trade_rows.append(dict(datetime=ts, target_ts=order["target_ts"], code=code,
                order_id=order["order_id"], holding_units=self._values[code] / adjusted,
                direction="buy" if quantity > 0 else "sell", source=order["source"],
                risk_event_id=order["risk_event_id"], target_weight=order["target_weight"],
                actual_weight=0.0, price=raw, adjusted_price=adjusted, adjustment_factor=factor,
                shares=abs(quantity), signed_shares=quantity,
                lots=abs(quantity) / share_rule(self._markets[code]).minimum,
                value=abs(quantity) * raw, adjusted_units=quantity / factor, fee=fee,
                holding_shares=self._values[code] / raw, holding_value=self._values[code],
                equity_before=self._execution_equity))
        self._risk.on_fill(code, before_shares, self._values[code] / raw, adjusted, ts)
        order["execution_ts"] = ts

    def _process_orders(self, ts, quotes):
        eligible = {}
        for code, order in list(self._pending.items()):
            from .tradability import permitted
            # Delisting exits are allowed at their scheduled final executable
            # close; all other orders share the daily execution barrier.
            if order['source'] != 'delist' or ts != self._delist_times.get(code):
                if not permitted(self, code, ts, order):
                    continue
            quote = quotes.get((code, order["metric"]))
            later = ts > order["target_ts"] if order["source"] == "risk" else ts >= order["target_ts"]
            if quote is not None and later:
                eligible[code] = (order, quote)
                self._mark(code, quote)
        if not eligible:
            return
        equity = self._equity()
        if equity == 0:
            for order, _ in eligible.values(): order['status'] = 'capital_exhausted'
            self._pending.clear()
            return
        if equity < 0:
            raise BacktestDataError(f"账户净资产为负，无法继续分配: {ts}")
        self._execution_equity = equity
        proposals = {}
        for code, (order, quote) in eligible.items():
            raw = quote[1]
            holding = self._values[code] / raw
            delta = (order["target_weight"] * equity - self._values[code]) / raw
            rule = share_rule(self._markets.get(code)) if abs(delta) > 1e-8 else None
            quantity, fraction = round_order(delta, holding, rule) if rule else (0, 0.0)
            proposals[code] = (delta, holding, rule, quantity, fraction)
        for code in sorted(proposals):
            _, _, _, q, fraction = proposals[code]
            if q < 0 or (q == 0 and fraction < 0):
                self._execute(code, *eligible[code], q, fraction, ts)
        buyers = [c for c, p in proposals.items() if p[3] > 0 or (p[3] == 0 and p[4] > 0)]
        cash_floor = min([0.0] + [float(o[0]["cash_weight"]) * equity for o in eligible.values()])
        available_cash = max(0.0, self._cash - cash_floor)

        def scaled(scale):
            result = {}
            for code in buyers:
                delta, holding, rule, _, _ = proposals[code]
                result[code] = round_order(delta * scale, holding, rule)
            return result

        def cost(items):
            return sum((q + f) * eligible[c][1][1] + self._fee(q, eligible[c][1][1]) for c, (q, f) in items.items())

        buy_orders = scaled(1.0)
        if cost(buy_orders) > available_cash + 1e-8:
            lo, hi = 0.0, 1.0
            for _ in range(64):
                mid = (lo + hi) / 2
                if cost(scaled(mid)) <= available_cash + 1e-9:
                    lo = mid
                else:
                    hi = mid
            buy_orders = scaled(lo)
        for code in sorted(buy_orders):
            q, fraction = buy_orders[code]
            if q or fraction:
                self._execute(code, *eligible[code], q, fraction, ts)
        for code, (order, _) in eligible.items():
            if order["source"] in {"risk", "listing_pause"} and abs(self._values[code]) > 1e-7:
                continue
            self._pending.pop(code, None)
            order["status"] = "applied" if order["execution_ts"] is not None else "no_trade"
            if order["execution_ts"] is None:
                order["execution_ts"] = ts
            if order["source"] == "strategy":
                self.actual_datetime.at[order["target_ts"], code] = ts
        for row in reversed(self._trade_rows):
            if row["datetime"] != ts:
                break
            row["actual_weight"] = self._values[row["code"]] / self._equity()
        self._rebalance_snapshots[ts] = (equity, dict(self._values), self._cash, dict(self._marks), dict(self._raw_marks))

    def _snapshot(self, ts, fresh_close):
        if ts >= ts.normalize() + self._clocks['close']:
            day = ts.normalize()
            gaps = self._normal_quote_gaps.get(day, ())
            status = self._status_daily
            for code in gaps:
                pending = self._pending.get(code)
                exposed = self._values[code] != 0 or (pending is not None and pending['target_weight'] != 0
                           and pending['target_ts'] <= ts)
                if exposed:
                    raise BacktestDataError('正常交易日缺少有效行情，不能寻找最近报价代替: '+code+' '+str(ts.normalize()))
            if status is not None and day in status.index:
                from .tradability import require_known_status
                for code in status.columns[status.loc[day].isna()]:
                    if self._values[code] != 0:
                        require_known_status(self,code,day)
        equity = self._equity()
        if equity < 0:
            raise BacktestDataError(f"账户净资产为负: {ts}")
        i = self._snapshot_index.get_loc(ts)
        panels = self._daily_panels
        values = panels["daily_position_value"][i]
        values[:-1] = np.fromiter(self._values.values(), dtype=np.float64, count=len(self.codes))
        values[-1] = self._cash
        if equity:
            np.divide(values, equity, out=panels["daily_weight"][i])
        else:
            panels["daily_weight"][i].fill(0.0)
        for name, amounts in (("daily_pnl", self._pnl), ("daily_fees", self._fees)):
            row = panels[name][i]
            row[:-1] = np.fromiter(amounts.values(), dtype=np.float64, count=len(self.codes))
            row[-1] = 0.0
        for price_name, position_name, marks in (
            ("daily_price", "position_units", self._marks),
            ("daily_raw_price", "position", self._raw_marks),
        ):
            price = panels[price_name][i]
            price[:-1] = np.fromiter(marks.values(), dtype=np.float64, count=len(self.codes))
            valid = price[:-1] > 0
            position = panels[position_name][i]
            position[:-1].fill(0.0)
            np.divide(values[:-1], price[:-1], out=position[:-1], where=valid)
            price[:-1][~valid] = np.nan
            price[-1], position[-1] = 1.0, self._cash
        self._valuation_rows.extend(dict(datetime=ts, code=c, stale=c not in fresh_close,
                                         missing_risk_observation=self.risk_config.enabled and c not in fresh_close)
                                    for c in self.codes if self._values[c] != 0)
        self._pnl = dict.fromkeys(self.codes, 0.0)
        self._fees = dict.fromkeys(self.codes, 0.0)

    def _run(self):
        self._cash = self.initial_amount
        self._values = dict.fromkeys(self.codes, 0.0)
        self._marks = dict.fromkeys(self.codes, 0.0)
        self._raw_marks = dict.fromkeys(self.codes, 0.0)
        self._factors = dict.fromkeys(self.codes, 1.0)
        self._pnl = dict.fromkeys(self.codes, 0.0)
        self._fees = dict.fromkeys(self.codes, 0.0)
        self._pending, self._order_rows, self._trade_rows = {}, [], []
        self._noop_targets = 0
        self._settlement_rows, self._valuation_rows = [], []
        self._rebalance_snapshots = {}
        self.actual_datetime = pd.DataFrame(pd.NaT, index=self.weight.index, columns=self.codes)
        signals = defaultdict(list)
        for ts, row in self.effective_target_weight.iterrows():
            if ts <= self.end:
                signals[ts].append(row)
        snapshots = {day + self._clocks["close"] for day in self.trade_days
                     if day + self._clocks["close"] <= self.end}
        snapshots.add(self.end)
        for retired in self._delist_dates.values():
            at = retired + self._clocks["close"]
            if self.start <= at <= self.end:
                snapshots.add(at)
        self._snapshot_index = pd.DatetimeIndex(sorted(snapshots), name="datetime")
        self._daily_panels = {
            name: np.empty((len(snapshots), len(self.codes) + 1), dtype=np.float64)
            for name in ("daily_position_value", "daily_weight", "daily_pnl", "daily_fees",
                         "daily_price", "daily_raw_price", "position", "position_units")
        }
        scheduled = defaultdict(list)
        for ts in signals.keys() | snapshots | set(self._delist_times.values()) | set(self._listing_pause_times.values()):
            scheduled[ts.normalize()].append(ts)

        fields = ['code', 'adjustment_factor'] + [key for m in self._metrics for key in (m, 'raw_' + m)]
        if self.market_bars.empty:
            ranges = {}
        else:
            # Validation has already sorted the rows by trade date and code.
            dates = pd.DatetimeIndex(self.market_bars.trade_date)
            days = dates.unique()
            starts = dates.searchsorted(days)
            ends = [*starts[1:], len(dates)]
            ranges = dict(zip(days, zip(starts, ends)))
        for day in sorted(scheduled.keys() | ranges.keys()):
            bounds = ranges.get(day)
            if bounds is None:
                quotes = {}
            else:
                lo, hi = bounds
                rows = zip(*(self.market_bars[field].iloc[lo:hi] for field in fields))
                quotes = self._quote_events_for_day(day, rows)
            for ts in sorted(quotes.keys() | set(scheduled.get(day, ()))):
                self._run_tick(ts, quotes.get(ts, {}), signals.get(ts, ()), ts in snapshots)
        self._finish()
        from .tradability import finish
        finish(self)

    def _quote_events_for_day(self, day, rows):
        start = self.start.normalize()
        slots = [(2 + 2*i, metric, day + self._clocks[metric]) for i, metric in enumerate(self._metrics)]
        slots = [(i, metric, ts) for i, metric, ts in slots if start <= ts <= self.end]
        if not slots:
            return {}
        events = defaultdict(dict)
        for row in rows:
            code, factor = row[:2]
            for i, metric, ts in slots:
                adjusted, raw = row[i:i+2]
                if pd.notna(adjusted):
                    events[ts][(code, metric)] = (float(adjusted), float(raw), float(factor))
        return events

    def _run_tick(self, ts, quotes, signals, snapshot):
        marks = {}
        for (code, metric), quote in quotes.items():
            if code not in marks or metric == "close":
                marks[code] = quote
        for code, quote in marks.items():
            self._mark(code, quote)
        from .tradability import delisting_events
        delisting_events(self, ts)
        from .listing_pause import trigger as listing_pause_trigger
        listing_pause_trigger(self, ts)
        for row in signals:
            signal_equity = self._equity()
            for code in self.active_codes:
                if code in self._delist_closed or code in self._listing_pause_blocked or signal_equity == 0:
                    continue
                if row[code] == 0 and self._values[code] == 0 and code not in self._pending and self._risk.accepts(code,ts):
                    self._noop_targets += 1
                    continue
                order = self._new_order(code, ts, row[code], self.metric, cash_weight=row["cash"])
                if not self._risk.accepts(code, ts):
                    order["status"] = "risk_blocked"
                    continue
                if code in self._pending:
                    self._pending[code]["status"] = "superseded"
                self._pending[code] = order
        self._process_orders(ts, quotes)
        # A selected proxy price (e.g. high at 15:00) is distinct from close valuation.
        fresh_close = {c: q for (c, m), q in quotes.items() if m == "close"}
        for code, quote in fresh_close.items():
            self._mark(code, quote)
        if snapshot:
            self._snapshot(ts, fresh_close)
            for code, quote in fresh_close.items():
                if code in self._listing_pause_blocked:
                    continue
                risk_event = self._risk.observe(code, quote[0], ts)
                if risk_event:
                    if code in self._pending:
                        self._pending[code]["status"] = "risk_cancelled"
                    self._pending[code] = self._new_order(code, ts, 0.0,
                        self.risk_config.execution_metric, source="risk", event_id=risk_event["event_id"])

    def _finish(self):
        columns = self.codes + ["cash"]
        def frame(rows):
            result = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=columns)
            result.index = pd.DatetimeIndex(result.index, name="datetime")
            return result.sort_index().astype(float)
        for name, values in self._daily_panels.items():
            setattr(self, name, pd.DataFrame(values, index=self._snapshot_index, columns=columns, copy=False))
        del self._daily_panels
        self.equivalent_position = self.position.copy()
        self.daily_amount = self.daily_position_value.sum(axis=1).rename("amount")
        self.daily_pnl_total = self.daily_pnl.sum(axis=1).rename("daily_pnl")
        self.daily_returns = self.daily_amount.pct_change(fill_method=None)
        if len(self.daily_returns):
            self.daily_returns.iloc[0] = self.daily_amount.iloc[0] / self.initial_amount - 1.0
        baseline = self.start.normalize()
        if len(self.daily_amount) and baseline >= self.daily_amount.index[0]:
            baseline = self.daily_amount.index[0] - pd.Timedelta(microseconds=1)
        self.nav = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([baseline], name="datetime")), self.daily_amount / self.initial_amount]).rename("nav")
        aw, cp, raw_cp, amounts = {}, {}, {}, {}
        for ts, (amount, values, cash, marks, raw_marks) in self._rebalance_snapshots.items():
            total = cash + sum(values.values())
            aw[ts] = {**{c: values[c] / total for c in self.codes}, "cash": cash / total}
            cp[ts] = {**marks, "cash": 1.0}
            raw_cp[ts] = {**raw_marks, "cash": 1.0}
            amounts[ts] = amount
        self.actual_weight, self.cost_price, self.raw_cost_price = frame(aw), frame(cp), frame(raw_cp)
        self.cost_ret = self.cost_price.pct_change(fill_method=None).fillna(0.0)
        self.cost_ret.attrs['index_role'] = 'execution_events'
        self.cost_price.attrs['index_role'] = 'execution_events'
        self.amount = pd.Series(amounts, dtype=float, name="amount")
        self.amount.index = pd.DatetimeIndex(self.amount.index, name="datetime")
        trade_columns = ["datetime", "target_ts", "order_id", "code", "direction", "source", "risk_event_id", "target_weight", "actual_weight", "price", "adjusted_price", "adjustment_factor", "shares", "signed_shares", "lots", "value", "adjusted_units", "holding_units", "fee", "holding_shares", "holding_value", "equity_before"]
        self.rebalance_log = pd.DataFrame(self._trade_rows, columns=trade_columns)
        self.order_log = pd.DataFrame(self._order_rows)
        self.synthetic_settlements = pd.DataFrame(self._settlement_rows, columns=["datetime", "order_id", "code", "shares", "price", "adjusted_price", "adjustment_factor", "adjusted_units", "cash_change", "source", "risk_event_id", "reason"])
        self.valuation_audit = pd.DataFrame(self._valuation_rows, columns=["datetime", "code", "stale", "missing_risk_observation"])
        risk_columns = ["event_id", "code", "reason", "trigger_ts", "entry_ts", "entry_price", "observed_price", "trigger_return", "side", "execution_metric", "status", "execution_ts"]
        self.risk_events = pd.DataFrame(self._risk.events, columns=risk_columns)
        self.trades = len(self.rebalance_log)
        self.units = 0
        self.nav.attrs.update(initial_nav=1.0, calculation_version=self.calculation_version)
        from betalens.analyst.trades import build_trade_cycles
        self.trade_cycles = build_trade_cycles(self.rebalance_log, self.synthetic_settlements, self.daily_position_value, self.daily_amount.index)

    def dump_to_excel(self, filepath):
        attrs = ["weight", "effective_target_weight", "actual_weight", "daily_weight", "cost_price", "raw_cost_price", "actual_datetime", "cost_ret", "amount", "position", "position_units", "daily_price", "daily_raw_price", "daily_amount", "nav", "daily_returns", "daily_position_value", "daily_pnl", "daily_pnl_total", "daily_fees", "rebalance_log", "order_log", "risk_events", "synthetic_settlements", "valuation_audit", "price_audit", "trade_status", "trade_status_matrix", "execution_blocks", "delist_events", "listing_pause_events", "valuation_adjustments"]
        metadata = {k: getattr(self, k) for k in ["symbol", "metric", "table_name", "initial_amount", "ftc", "ptc", "start", "end", "trades", "calculation_version"]}
        attrs.extend(["trade_cycles", "research_schedule", "research_forward_returns", "research_group_nav", "research_group_coverage", "research_group_accounting", "research_group_executions", "factor_values"])
        attrs.extend(["pit_validation", "neutralize_stats"])
        if hasattr(self, 'research_group_policy'):
            metadata['research_group_policy'] = json.dumps(self.research_group_policy, ensure_ascii=False)
        metadata.update(execution_policy=json.dumps(self.execution_policy, ensure_ascii=False),
                        risk=json.dumps(asdict(self.risk_config), ensure_ascii=False),
                        price_time_map=json.dumps(self.price_time_map, ensure_ascii=False),
                        data_sources=json.dumps(self.data_sources, ensure_ascii=False),
                        position_semantics="dividend-reinvested equivalent shares")
        from .exports import write_dump
        return write_dump(filepath, metadata, ((name, getattr(self, name, None)) for name in attrs))
