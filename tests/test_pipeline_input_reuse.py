"""Batching and reuse retain per-pair PIT, missing-price and source contracts."""
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from betalens.datafeed.contracts import VersionConflictError
from betalens.datafeed.daily import _subscription_identity
from betalens.datafeed.industry import _query_industry_pairs, query_industry, _IndustryLabelSnapshot, iter_industry_label_panels
from betalens.datafeed.readers import PostgresReader
from betalens.factor import preprocessing, research
from datafeed_support import industry_scope, reference_reader
from test_datafeed_research import industry_reader

CONFIG = dict(backend='postgres', pit_policy='research', host='localhost', port=5432,
              dbname='test', schema='test', user='reader')


def feed_for(reader, sheet='security_industry_membership'):
    return SimpleNamespace(_reader=reader, sheet=sheet, pit_policy=reader.pit_policy, close=lambda: None)


def test_industry_batch_matches_exact_pairs_at_version_cutover():
    reader = industry_reader()
    pairs = [('2021-07-31', 'A'), ('2021-08-01', 'X'), ('2021-08-01', 'A')]
    expected = pd.concat([query_industry(reader, [code], [day]) for day, code in pairs], ignore_index=True)
    actual = _query_industry_pairs(feed_for(reader), pairs)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.ind_name.tolist() == ['SW2014-1', None, 'SW2021-1']


@pytest.mark.parametrize('strict', [False, True])
def test_frozen_label_projection_matches_full_query_and_preserves_visibility(strict):
    reader = (reference_reader('industry', [('r', [industry_scope()], 'publish')])
              if strict else industry_reader())
    source = feed_for(reader, 'stock_industry_membership_versions' if strict else 'security_industry_membership')
    pairs = [('2024-01-02', 'A'), ('2024-01-04', 'A'), ('2024-01-04', 'X')]
    expected = _query_industry_pairs(source, pairs, 'SW2021')[['code', 'query_date', 'ind_name']]
    snapshot = _IndustryLabelSnapshot(source, ['A', 'X'], 'SW2021')
    actual = _query_industry_pairs(source, pairs, 'SW2021', snapshot=snapshot)
    pd.testing.assert_frame_equal(actual, expected)
    if strict:
        reader.tables[source.sheet][0]['industry_name'] = 'tampered'
        with pytest.raises(VersionConflictError):
            _IndustryLabelSnapshot(source, ['A'], 'SW2021')


def test_batch_does_not_evaluate_unrequested_cartesian_conflicts():
    reader = industry_reader()
    template = next(r for r in reader.tables['security_industry_membership']
                    if r['scheme_code'] == 'SW2021' and r['industry_code'] == '21')
    reader.tables['security_industry_membership'] += [
        dict(template, security_code='B', valid_to=date(2024, 1, 1)),
        dict(template, security_code='B', valid_from=date(2023, 1, 1), valid_to=date(2024, 1, 1))]
    actual = _query_industry_pairs(feed_for(reader), [('2023-01-02', 'A'), ('2024-01-02', 'B')])
    assert actual.ind_name.iloc[0] == 'SW2021-1' and pd.isna(actual.ind_name.iloc[1])
    with pytest.raises(VersionConflictError):
        _query_industry_pairs(feed_for(reader), [('2023-01-02', 'B')])


def test_strict_batch_retains_publication_visibility_and_missing_scope():
    reader = reference_reader('industry', [('r', [industry_scope()], 'publish')])
    source = feed_for(reader, 'stock_industry_membership_versions')
    pairs = [('2024-01-02', 'A'), ('2024-01-04', 'A'), ('2024-01-04', 'X')]
    actual = _query_industry_pairs(source, pairs, 'SW2021')
    expected = pd.concat([query_industry(reader, [code], [day], 'SW2021',
                          table_name=source.sheet) for day, code in pairs], ignore_index=True)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.ind_code.isna().tolist() == [True, False, True]
    reader.tables[source.sheet][0]['industry_name'] = 'tampered'
    with pytest.raises(VersionConflictError):
        _query_industry_pairs(source, pairs, 'SW2021')


def test_industry_panel_batches_and_retains_input_timestamps_and_pair_set(monkeypatch):
    reader = industry_reader()
    monkeypatch.setattr(preprocessing, 'Datafeed', lambda *a: feed_for(reader))
    stamps = list(pd.bdate_range('2024-01-02', periods=35) + pd.Timedelta(hours=15))
    stamps.insert(1, stamps[0] + pd.Timedelta(hours=1))
    data = pd.DataFrame([(at, code) for i, at in enumerate(stamps)
                         for code in (['A'] if i % 2 else ['A', 'X'])], columns=['input_ts', 'code'])
    result = preprocessing.query_industry_panel(data, industry_table='security_industry_membership', verbose=False)
    assert reader.calls.count('security_industry_membership') == 1
    assert result.index.tolist() == list(data.itertuples(index=False, name=None))
    assert result.loc[(stamps[0], 'A')] == 'SW2021-1'
    assert result.loc[(stamps[1], 'A')] == 'SW2021-1'
    assert result[result.index.get_level_values('code') == 'X'].isna().all()


@pytest.mark.parametrize('strict', [False, True])
def test_public_industry_chunks_share_one_read_and_keep_daily_visibility(strict):
    reader = (reference_reader('industry', [('r', [industry_scope()], 'publish')])
              if strict else industry_reader())
    source = feed_for(reader, 'stock_industry_membership_versions' if strict else 'security_industry_membership')
    days = list(pd.bdate_range('2024-01-02', periods=65))
    expected = query_industry(source, ['A', 'X'], days, 'SW2021', table_name=source.sheet)
    expected = expected.pivot(index='query_date', columns='code', values='ind_name').reindex(index=days, columns=['A','X'])
    reader.calls.clear()
    chunks = list(iter_industry_label_panels(source, ['A','X'], days, 'SW2021'))
    assert [len(part) for part in chunks] == [30,30,5]
    actual = pd.concat(chunks)
    pd.testing.assert_frame_equal(actual, expected)
    assert all(part.attrs['industry_snapshot'] == chunks[0].attrs['industry_snapshot'] for part in chunks)
    assert actual.X.isna().all()
    assert reader.calls.count(source.sheet) == 1


def test_public_industry_snapshot_is_not_reloaded_between_chunks():
    reader = industry_reader()
    source = feed_for(reader)
    days = list(pd.bdate_range('2024-01-02', periods=65))
    chunks = iter_industry_label_panels(source, ['A'], days, 'SW2021')
    first = next(chunks)
    reader.tables['security_industry_membership'].clear()
    rest = list(chunks)
    assert all(part.A.eq(first.A.iloc[0]).all() for part in rest)
    assert reader.calls.count(source.sheet) == 1


@pytest.fixture
def market(monkeypatch):
    days = pd.bdate_range('2024-01-02', periods=4, name='trade_date')
    panels = {field: pd.DataFrame({'A': [10., 11., np.nan, 13.], 'B': [20., np.nan, 22., 23.]}, index=days)
              .rename_axis(columns='code') * scale for field, scale in [('close', 1), ('open', .9)]}
    for panel in panels.values():
        panel.attrs = {'pit_policy': 'research', 'availability_upper': {
            day.date().isoformat(): (day + pd.Timedelta(days=1)).isoformat() for day in days}}
    calls = []
    class Feed:
        backend = 'postgres'
        pit_policy = 'research'
        def __init__(self, sheet):
            self.sheet = sheet
            self._reader = SimpleNamespace(config=CONFIG.copy())
        def query_daily_market(self, codes, start, end, metrics):
            calls.append((codes, list(metrics)))
            return {field: panels[field].loc[str(start):str(end)].reindex(columns=codes) for field in metrics}
        def close(self): pass
    monkeypatch.setattr('betalens.datafeed.Datafeed', Feed)
    monkeypatch.setattr('betalens.datafeed.config.load_subscription_config', lambda: CONFIG.copy())
    bars = panels['close'][['A']].stack(future_stack=True).rename('close').reset_index()
    bars['raw_close'] = bars['close']
    bt = SimpleNamespace(end=days[-1], trade_days=days, market_bars=bars,
        _research_price_source=_subscription_identity(Feed('market_daily_post_adjusted')),
        _research_price_coverage=(days[0], days[-1], ('A',)))
    return days, panels, calls, bt


def test_paired_reuse_queries_only_missing_securities_and_keeps_missing_prices(market):
    days, panels, calls, bt = market
    schedule = research.build_rebalance_schedule([days[0], days[1]], [days[1], days[2]])
    factors = pd.DataFrame({'signal_date': [days[0]] * 2, 'code': ['A', 'B'], 'group': [1, 1]})
    original = SimpleNamespace(end=bt.end, trade_days=days)
    research.attach_research(original, factors, schedule, 1)
    calls.clear()
    research.attach_research(bt, factors, schedule, 1)
    assert calls == [(['B'], ['close'])]
    assert bt.research_price_reuse['close'] == dict(input_columns=0, execution_columns=1, queried_columns=1)
    for name in ('research_forward_returns', 'research_group_nav', 'research_group_coverage'):
        pd.testing.assert_frame_equal(getattr(bt, name), getattr(original, name))
    assert np.isfinite(bt.research_group_nav.iloc[1, 0])  # Unfilled allocations remain cash.


def test_raw_snapshot_is_owned_before_factor_masking(market):
    days, panels, calls, bt = market
    owned = research._capture_research_inputs(panels, table_name='market_daily_post_adjusted',
        codes=['A', 'B'], start=days[0], end=days[-1])
    panels['close'].iloc[0, 0] = np.nan
    result = research._research_prices(bt, ['A', 'B'], days[0].date(), days[-1].date(), 'close', owned)
    assert calls == [] and result['close'].iloc[0, 0] == 10.
    assert pd.isna(result['close'].iloc[1, 1])


@pytest.mark.parametrize('damage', ['filtered', 'raw_table', 'policy', 'coverage', 'different_database', 'missing_field'])
def test_reuse_falls_back_for_incompatible_scope_or_field(market, damage):
    days, panels, calls, bt = market
    args = dict(table_name='market_daily_post_adjusted', codes=['A', 'B'], start=days[0], end=days[-1])
    if damage == 'filtered': args['filters'] = {'asset_type': 'stock'}
    if damage == 'raw_table': args['table_name'] = 'market_daily_raw'
    if damage == 'policy':
        for panel in panels.values(): panel.attrs['pit_policy'] = 'strict'
    if damage == 'coverage': args['start'] = days[1]
    owned = research._capture_research_inputs(panels, **args)
    if damage == 'different_database': owned.identity = ('different',)
    if damage == 'missing_field': owned.panels.pop('open')
    bt._research_price_source = None
    field = 'open' if damage == 'missing_field' else 'close'
    result = research._research_prices(bt, ['A', 'B'], days[0].date(), days[-1].date(), field, owned)
    assert any(field in metrics for _, metrics in calls)
    pd.testing.assert_frame_equal(result[field], panels[field])


def test_execution_reuse_does_not_cross_table_and_queries_only_uncovered_date_edges(market):
    days, panels, calls, bt = market
    identity = bt._research_price_source
    bt._research_price_source = ('market_daily_raw', *identity[1:])
    research._research_prices(bt, ['A', 'B'], days[0].date(), days[-1].date(), 'close', None)
    assert calls == [(['A', 'B'], ['close'])]
    calls.clear()
    bt._research_price_source = identity
    bt._research_price_coverage = (days[1], days[-1], ('A',))
    result = research._research_prices(bt, ['A'], days[0].date(), days[-1].date(), 'close', None)
    assert calls == [(['A'], ['close'])]
    assert bt.research_price_queries == [dict(codes=1, start=str(days[0].date()), end=str(days[0].date()), metrics=['close'])]
    pd.testing.assert_frame_equal(result['close'], panels['close'][['A']], check_freq=False)


def test_partial_execution_coverage_keeps_interior_gaps_and_missing_stock_fallback(market):
    days, panels, calls, bt = market
    bt._research_price_coverage = (days[1], days[-2], ('A',))
    result = research._research_prices(bt, ['A', 'B'], days[0].date(), days[-1].date(), 'close', None)
    pd.testing.assert_frame_equal(result['close'], panels['close'], check_freq=False)
    assert bt.research_price_queries == [
        dict(codes=1, start=str(days[0].date()), end=str(days[0].date()), metrics=['close']),
        dict(codes=1, start=str(days[-1].date()), end=str(days[-1].date()), metrics=['close']),
        dict(codes=1, start=str(days[0].date()), end=str(days[-1].date()), metrics=['close'])]
    assert pd.isna(result['close'].at[days[2], 'A'])


def test_postgres_tuple_mapping_retains_decimal_null_and_timestamp():
    values = (Decimal('1.2345678901'), None, pd.Timestamp('2024-01-02T08:30Z'))
    cursor = SimpleNamespace(description=[('price',), ('nullable',), ('at',)],
                             execute=lambda *a: None, fetchall=lambda: [values])
    reader = object.__new__(PostgresReader)
    reader.cursor = cursor
    assert reader.execute('SELECT price, nullable, at FROM example') == [dict(zip(['price', 'nullable', 'at'], values))]
    assert set(reader.last_query) == {'query_id', 'execute_seconds', 'fetch_seconds', 'mapping_seconds', 'rows'}
    assert reader.last_query['rows'] == 1
