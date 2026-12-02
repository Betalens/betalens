"""Dated cash accounting must not depend on future fills or future prices."""
import numpy as np
import pandas as pd
import pytest

from betalens.factor.group_accounting import ResearchExecutionContext, execution_factor_rows
from betalens.factor.research import ideal_group_nav


def case():
    days = pd.bdate_range("2024-01-02", periods=7)
    close = pd.DataFrame({"A": [100., 100., np.nan, np.nan, 200., 200., 200.],
                          "B": [100.] * 7, "C": [100.] * 7}, index=days)
    schedule = pd.DataFrame(dict(valid=[True, True], signal_date=days[[0, 2]],
                                 target_ts=days[[0, 2]] + pd.Timedelta(minutes=10)))
    factors = pd.DataFrame(dict(signal_date=days[[0, 2]], code=["A", "B"], group=[1, 1]))
    status = pd.DataFrame(1, index=days, columns=close.columns)
    status.loc[days[2:4], "A"] = 0
    context = ResearchExecutionContext(status=status, volume=close.notna().astype(float))
    return days, close, schedule, factors, context


def test_delayed_exit_is_not_credited_before_actual_sale():
    days, close, schedule, factors, context = case()
    nav, _ = ideal_group_nav(close, close, factors, schedule, 1, execution_context=context)
    np.testing.assert_allclose(nav.G1, [1, 1, 1, 1, 2, 2, 2])
    ledger, fills = context.audit["accounting"], context.audit["executions"]
    assert ledger.iloc[2].locked_value == 1
    assert ledger.iloc[2].cash == 0
    assert fills.loc[fills.code.eq("B"), "datetime"].min() == days[4] + pd.Timedelta(hours=15)
    np.testing.assert_allclose(ledger.cash + ledger.position_value, ledger.nav)
    assert (ledger.reserved_cash <= ledger.cash + 1e-10).all()
    changed = close.copy()
    changed.loc[days[4]:, "A"] = 300
    other, _ = ideal_group_nav(changed, changed, factors, schedule, 1, execution_context=context)
    pd.testing.assert_frame_equal(nav.iloc[:4], other.iloc[:4])


def test_delayed_cash_uses_latest_group_and_preserves_existing_drift():
    days, close, schedule, factors, context = case()
    schedule.loc[2] = [True, days[3], days[3] + pd.Timedelta(minutes=10)]
    factors.loc[2] = [days[3], "C", 1]
    ideal_group_nav(close, close, factors, schedule, 1, execution_context=context)
    fills = context.audit["executions"]
    assert "B" not in fills.code.tolist()
    assert fills.iloc[-1].code == "C"


def test_suspended_buyer_keeps_cash_and_future_entry_cannot_rewrite_prefix():
    days, close, schedule, factors, context = case()
    factors = factors.iloc[:1].copy()
    factors.code = "A"
    close.loc[days[:3], "A"] = np.nan
    context.status.loc[days[:3], "A"] = 0
    context.volume = close.notna().astype(float)
    schedule = schedule.iloc[:1]
    nav, _ = ideal_group_nav(close, close, factors, schedule, 1, execution_context=context)
    np.testing.assert_allclose(nav.G1.iloc[:4], [1, 1, 1, 1])
    assert context.audit["accounting"].iloc[0].reserved_cash == 1
    prefix, _ = ideal_group_nav(close.iloc[:2], close.iloc[:2], factors, schedule, 1,
                               execution_context=ResearchExecutionContext(
                                   status=context.status.iloc[:2], volume=context.volume.iloc[:2]))
    pd.testing.assert_frame_equal(nav.iloc[:2], prefix)


def test_normal_missing_price_and_unknown_status_are_errors():
    _, close, schedule, factors, context = case()
    context.status[:] = 1
    with pytest.raises(ValueError, match="缺少有效行情"):
        ideal_group_nav(close, close, factors, schedule, 1, execution_context=context)
    context.status.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="停牌覆盖缺口"):
        ideal_group_nav(close, close, factors, schedule, 1, execution_context=context)


def test_invalid_factor_rows_do_not_enter_positions_or_require_status():
    days = pd.bdate_range("2024-01-02", periods=3)
    close = pd.DataFrame({"A": [100.] * 3, "990018.SH": [np.nan] * 3}, index=days)
    schedule = pd.DataFrame(dict(valid=[True], signal_date=[days[0]],
                                 target_ts=[days[0] + pd.Timedelta(minutes=10)]))
    factors = pd.DataFrame({"signal_date": [days[0], days[0]],
                            "code": ["A", "990018.SH"],
                            "factor_value": [1., np.nan],
                            "group": [1, np.nan]})
    status = pd.DataFrame({"A": pd.array([1, 1, 1], dtype="Int8"),
                           "990018.SH": pd.array([pd.NA] * 3, dtype="Int8")}, index=days)
    context = ResearchExecutionContext(status=status, volume=close.notna().astype(float))

    ideal_group_nav(close, close, factors, schedule, 1, execution_context=context)

    assert context.audit["executions"].code.tolist() == ["A"]


def test_nullable_group_labels_produce_boolean_selection_mask():
    day = pd.Timestamp("2024-01-02")
    schedule = pd.DataFrame(dict(valid=[True], signal_date=[day],
                                 target_ts=[day + pd.Timedelta(minutes=10)]))
    factors = pd.DataFrame({"signal_date": [day, day], "code": ["A", "B"],
                            "group": pd.array([1, pd.NA], dtype="Int64")})

    rows = execution_factor_rows(factors, schedule, 10)

    assert rows.code.tolist() == ["A"]
    assert rows.group.tolist() == [1]


def test_quote_only_and_terminal_horizon_do_not_search_beyond_end():
    days, close, schedule, factors, _ = case()
    context = ResearchExecutionContext(end_time=days[3] + pd.Timedelta(hours=15))
    nav, _ = ideal_group_nav(close, close, factors, schedule, 1, execution_context=context)
    assert nav.attrs["execution_basis"] == "quote_only"
    assert nav.iloc[4:].isna().all().all()
    assert not context.audit["executions"].code.eq("B").any()


def test_explicit_retrospective_delist_policy_remains_disclosed():
    days, close, schedule, factors, context = case()
    context.lifecycles = {"A": {"delist_date": days[-1].date()}}
    nav, _ = ideal_group_nav(close, close, factors, schedule.iloc[:1], 1, execution_context=context)
    assert nav.attrs["uses_hindsight"]
    assert context.audit["executions"].reason.eq("last_tradable_close_hindsight").any()
    context.pit_policy = "strict"
    with pytest.raises(ValueError, match="事后退市"):
        ideal_group_nav(close, close, factors, schedule, 1, execution_context=context)


def test_late_cash_adds_equal_tranches_without_selling_new_holdings():
    days = pd.bdate_range('2024-01-02', periods=6)
    close = pd.DataFrame({'A': [100.] * 6, 'D': [100., 100., np.nan, np.nan, 100., 100.],
                          'B': [100., 100., 100., 200., 200., 400.], 'C': [100.] * 6}, index=days)
    schedule = pd.DataFrame(dict(valid=True, signal_date=days[[0, 2]],
                                 target_ts=days[[0, 2]] + pd.Timedelta(minutes=10)))
    factors = pd.DataFrame([(days[0], c, 1) for c in ['A', 'D']] +
                           [(days[2], c, 1) for c in ['B', 'C']], columns=['signal_date', 'code', 'group'])
    context = ResearchExecutionContext()
    nav, _ = ideal_group_nav(close, close, factors, schedule, 1, execution_context=context)
    assert nav.G1.iloc[-1] == pytest.approx(2.)
    last_day = context.audit['executions'].loc[lambda x: x.datetime.eq(days[4] + pd.Timedelta(hours=15))]
    assert last_day.loc[last_day.side.eq('sell'), 'code'].tolist() == ['D']
    np.testing.assert_allclose(last_day.loc[last_day.side.eq('buy'), 'cash_change'], [-.25, -.25])


def test_close_delisting_proceeds_can_fund_same_timestamp_buys():
    days, close, schedule, factors, context = case()
    context.lifecycles = {'A': {'delist_date': days[4].date()}}
    # A's final tradable day is day 1, when the current group also contains B.
    factors.loc[len(factors)] = [days[0], 'B', 1]
    ideal_group_nav(close, close, factors, schedule.iloc[:1], 1, execution_context=context)
    fills = context.audit['executions']
    at = days[1] + pd.Timedelta(hours=15)
    assert fills.loc[fills.datetime.eq(at) & fills.side.eq('buy'), 'code'].tolist() == ['B']


def scalar_quote_account(close, execution, schedule, factors, metric):
    """Small dictionary ledger, intentionally independent of the array engine."""
    cash, holdings, sells, budgets, marks = 1., {}, set(), {}, {}
    output = []
    desired = []
    clock = pd.Timedelta(hours=9, minutes=30) if metric == "open" else pd.Timedelta(hours=15)
    targets = dict(zip(schedule.target_ts, schedule.signal_date))
    active = False
    for day in close.index:
        events = {day + clock, day + pd.Timedelta(hours=15)} | {t for t in targets if t.normalize() == day}
        for at in sorted(events):
            if at in targets:
                active = True
                desired = factors.loc[factors.signal_date.eq(targets[at]), "code"].unique().tolist()
                sells = set(holdings)
                budgets = {c: cash / len(desired) for c in desired}
            if not active:
                continue
            if at == day + clock:
                proceeds = 0.
                for code in list(sells):
                    p = execution.at[day, code]
                    if pd.notna(p):
                        proceeds += holdings.pop(code) * p
                        sells.remove(code)
                cash += proceeds
                if desired:
                    for code in desired:
                        budgets[code] = budgets.get(code, 0.) + proceeds / len(desired)
                for code, budget in list(budgets.items()):
                    p = execution.at[day, code]
                    if pd.notna(p):
                        holdings[code] = holdings.get(code, 0.) + budget / p
                        cash -= budget
                        budgets[code] = 0.
                        marks[code] = p
            if at == day + pd.Timedelta(hours=15):
                for code in close:
                    p = close.at[day, code]
                    if pd.notna(p):
                        marks[code] = p
        output.append(cash + sum(q * marks[c] for c, q in holdings.items()) if active else np.nan)
    return output


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("metric", ["open", "close"])
def test_array_account_matches_independent_scalar_ledger(seed, metric):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-02", periods=15)
    close = pd.DataFrame(rng.uniform(50, 200, (15, 4)), index=days, columns=list("ABCD"))
    execution = close * rng.uniform(.95, 1.05, close.shape)
    execution[rng.random(close.shape) < .25] = np.nan
    close[rng.random(close.shape) < .15] = np.nan
    schedule = pd.DataFrame(dict(valid=True, signal_date=days[::3],
                                 target_ts=days[::3] + pd.Timedelta(minutes=10)))
    factors = pd.DataFrame([(day, c, 1) for day in days[::3] for c in rng.choice(list("ABCD"), 2, replace=False)],
                           columns=["signal_date", "code", "group"])
    actual, _ = ideal_group_nav(close, execution, factors, schedule, 1, metric=metric)
    np.testing.assert_allclose(actual.G1, scalar_quote_account(close, execution, schedule, factors, metric),
                               rtol=1e-12, atol=1e-12)
