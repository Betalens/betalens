from copy import deepcopy
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from betalens.factor import mining
from betalens.factor.mining_cache import CacheRequest, MiningCache


def prepared(monkeypatch, tmp_path, cached, missing_field=None):
    import betalens.datafeed as datafeed
    days = pd.date_range('2025-01-01', periods=3)
    calls = {'market': [], 'industry': [], 'pit': [], 'status': []}
    scheme = {'scheme_code': 'SW2021', 'level': 1}
    factor = SimpleNamespace(name='TEST', inputs={'c': 'close', 'alias': 'close', 'o': 'open'},
        table_name='market_daily_post_adjusted', query_filters={'asset_type': 'stock'}, index_code='INDEX',
        backtest_metric='close', mask_inputs_by_pit=True, use_industry=True, use_mktcap=True,
        neutralize=True, industry_inputs={'sector': scheme}, industry_scheme=scheme)
    spec = mining.MiningSpec(factor, warmup_days=lambda p: p['lookback'])
    class Feed:
        def __init__(self, table): self.table = table
        def close(self): pass
        def get_index_universe_panel(self, index, dates, **kwargs):
            calls['pit'].append((index, dates, kwargs))
            return {day.date(): {'A'} if n < 2 else {'B'} for n, day in enumerate(days)}
        def query_daily_market(self, **kwargs):
            calls['market'].append(kwargs)
            panels = {m: pd.DataFrame([[float((n + 1) * 10), float((n + 1) * 10 + 1)]
                                       for n in range(len(days))], index=days, columns=['A', 'B'])
                      for m in kwargs['metrics']}
            for panel in panels.values():
                panel.attrs['availability_upper'] = {day.date().isoformat():
                    (day + pd.Timedelta(hours=15)).isoformat() for day in days}
            if missing_field:
                panels[missing_field].iloc[:, :] = np.nan
            return panels
    monkeypatch.setattr(datafeed, 'Datafeed', Feed)
    monkeypatch.setattr(datafeed, 'get_absolute_trade_days', lambda *a, **k: list(days.date))
    def industry(scheme, universe, dates, index):
        calls['industry'].append(deepcopy(scheme))
        result = pd.DataFrame('BANK', index=index, columns=universe)
        result.attrs['revision_hash'] = 'checked'
        return result
    def status(universe, dates):
        calls['status'].append(1)
        return pd.DataFrame(1, index=days, columns=universe, dtype=np.int8)
    monkeypatch.setattr(mining, '_fetch_industry_wide', industry)
    monkeypatch.setattr(mining, '_fetch_trade_status', status)
    data = mining._fetch_data(spec, ('2025-01-03', '2025-01-03'), {'cache': {'data_enabled': cached}},
                              {'lookback': 2}, tmp_path)
    return data, spec, calls


@pytest.mark.parametrize('cached', [False, True])
def test_prepare_batches_fields_and_pit_deduplicates_industry_and_keeps_prices_unmasked(monkeypatch, tmp_path, cached):
    data, spec, calls = prepared(monkeypatch, tmp_path, cached)
    assert len(calls['market']) == len(calls['pit']) == len(calls['industry']) == len(calls['status']) == 1
    assert calls['market'][0]['metrics'] == ['close', 'open', 'circulating_market_value']
    assert calls['pit'][0][2] == {'allow_missing': False}
    assert pd.isna(data.inputs['c'].loc['2025-01-01', 'B'])
    assert data.price.loc['2025-01-01', 'B'] == 11
    assert data.execution_price.loc['2025-01-01', 'B'] == 11
    assert data.auxiliary_inputs['mktcap'].loc['2025-01-01', 'B'] == 11
    assert 'availability_upper' in data.inputs['c'].attrs
    assert data.inputs['sector'].attrs == {'revision_hash': 'checked'}
    assert data.industry_by_scheme['neutralize'].attrs == {'revision_hash': 'checked'}
    mining._validate_input_coverage(spec, {'lookback': 1}, data)
    with pytest.raises(ValueError, match='coverage'):
        mining._validate_input_coverage(spec, {'lookback': 3}, data)
    spec.factor_spec.query_filters = {'asset_type': 'fund'}
    with pytest.raises(ValueError, match='coverage'):
        mining._validate_input_coverage(spec, {'lookback': 2}, data)


def test_cache_and_memory_have_identical_frames_and_metadata(monkeypatch, tmp_path):
    memory, _, _ = prepared(monkeypatch, tmp_path / 'memory', False)
    disk, _, _ = prepared(monkeypatch, tmp_path / 'disk', True)
    for name in memory.inputs:
        pd.testing.assert_frame_equal(memory.inputs[name], disk.inputs[name], check_freq=False)
        assert memory.inputs[name].attrs == disk.inputs[name].attrs
    for role in ['price', 'execution_price', 'trade_status']:
        pd.testing.assert_frame_equal(getattr(memory, role), getattr(disk, role), check_freq=False)
    assert memory.input_contract == disk.input_contract
    sliced = mining._slice_data(disk, '2025-01-02', '2025-01-03')
    assert len(sliced.auxiliary_inputs['mktcap']) == 2
    assert set(sliced.auxiliary_inputs['mktcap'].attrs['availability_upper']) == {'2025-01-02', '2025-01-03'}
    assert len(disk.auxiliary_inputs['mktcap'].attrs['availability_upper']) == 3
    sliced.pit[date(2025, 1, 2)].clear()
    assert disk.pit[date(2025, 1, 2)] == {'A'}


def test_rolling_slice_only_uses_availability_from_its_input_rows():
    from betalens.factor.research import build_rebalance_schedule
    value = pd.DataFrame({'A': [1., 2., 3.]}, index=pd.to_datetime(['2024-01-02', '2024-02-01', '2024-02-02']))
    value.attrs = {'pit_policy': 'strict', 'availability_upper': {
        '2024-01-02': '2024-03-04T15:00:00', '2024-02-01': '2024-02-01T15:00:00',
        '2024-02-02': '2024-02-05T09:00:00'}}
    sliced = mining._slice_frame(value, '2024-02-01', '2024-02-02')
    assert set(sliced.attrs['availability_upper']) == {'2024-02-01', '2024-02-02'}
    assert sliced.attrs['pit_policy'] == 'strict'
    # Direct slicing by a custom adapter can bring stale pandas attrs as well.
    for panel in (sliced, value.iloc[1:]):
        schedule = build_rebalance_schedule(panel.index, ['2024-02-02', '2024-02-05'], wides={'x': panel})
        assert schedule.valid.tolist() == [True, False]


def test_all_null_market_input_names_the_required_field(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match=r'o \(open\)'):
        prepared(monkeypatch, tmp_path, False, missing_field='open')


def test_cache_signature_separates_backend_and_pit_policy(monkeypatch, tmp_path):
    _, spec, _ = prepared(monkeypatch, tmp_path, False)
    args = spec, '2025-01-01', '2025-01-03', {}, ['A'], None
    signatures = {mining._cache_signature(*args, source={'backend': backend, 'pit_policy': policy})
                  for backend in ('postgres', 'clickhouse') for policy in ('research', 'strict')}
    assert len(signatures) == 4


def test_candidate_mutations_cannot_change_shared_data_or_price_roles(monkeypatch, tmp_path):
    data, _, _ = prepared(monkeypatch, tmp_path, False)
    expected = data.inputs['c'].copy(deep=True)
    trial = mining._candidate_data(data)
    trial.inputs['c'].iloc[0, 0] = -100
    trial.inputs['c'].attrs['availability_upper'].clear()
    trial.price.iloc[0, 0] = -200
    trial.pit[date(2025, 1, 1)].clear()
    trial.universe.clear()
    pd.testing.assert_frame_equal(data.inputs['c'], expected)
    assert data.inputs['c'].attrs == expected.attrs
    assert data.price.iloc[0, 0] == 10 and data.pit[date(2025, 1, 1)] == {'A'}
    assert data.universe == ['A', 'B']
    assert trial.inputs['alias'].iloc[0, 0] == 10


def test_market_cap_neutralization_only_consumes_prepared_input(monkeypatch, tmp_path):
    import betalens.factor.preprocessing as preprocessing
    data, _, _ = prepared(monkeypatch, tmp_path, False)
    factor = SimpleNamespace(name='F', winsorize_method='none', standardize_method='none',
                             neutralize=True, use_mktcap=True, use_industry=False)
    calls = []
    def neutralize(series, **kwargs):
        calls.append(kwargs['log_market_cap'].copy())
        return series
    monkeypatch.setattr(preprocessing, 'neutralize_factor', neutralize)
    monkeypatch.setattr(mining, '_fetch_daily_wide', lambda *a, **k: pytest.fail('candidate queried market data'))
    monkeypatch.setattr(mining, '_fetch_daily_wides', lambda *a, **k: pytest.fail('candidate queried market data'))
    value = pd.DataFrame({'input_ts': pd.to_datetime(['2025-01-01', '2025-01-01']), 'code': ['A', 'B'], 'F': [1., 2.]})
    mining._preprocess(value, factor, [date(2025, 1, 1)], data)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0].to_numpy(), np.log([10., 11.]))


def test_cache_roundtrips_typed_attrs_and_distinguishes_auxiliary_names(tmp_path):
    values = pd.DataFrame({'A': [1., 2.]}, index=pd.date_range('2025-01-01', periods=2, name='trade_date'))
    values.columns.name = 'code'
    values.attrs = {'at': pd.Timestamp('2025-01-01', tz='Asia/Shanghai'),
                    'proof': ('revision', date(2025, 1, 1), Decimal('1.000000000001'), np.int64(7)),
                    'ids': {'A', 'B'}, 'false': np.bool_(False), 'unknown': pd.NA, 'missing_at': pd.NaT}
    aux = values * 10
    aux.attrs = deepcopy(values.attrs)
    def build():
        return dict(inputs={'mktcap': values}, price=values, execution_price=values,
            trade_status=pd.DataFrame(1, index=values.index, columns=values.columns, dtype='int8'),
            industry_by_scheme={}, auxiliary_inputs={'mktcap': aux}, pit=None, universe=['A'], metadata={})
    cache = MiningCache.open_or_build(CacheRequest(tmp_path, 'typed'), build)
    pd.testing.assert_frame_equal(cache.load('mktcap', group='inputs'), values, check_freq=False)
    pd.testing.assert_frame_equal(cache.load('mktcap', group='auxiliary_inputs'), aux, check_freq=False)
    assert cache.load('price').attrs == values.attrs
    with pytest.raises(ValueError, match='group'):
        cache.load('mktcap', group='unknown')


def test_old_cache_is_rejected_without_rewriting_it(tmp_path):
    path = tmp_path / 'input_manifest.json'
    original = json.dumps({'schema_version': 5, 'cache_signature': 'old'})
    path.write_text(original)
    with pytest.raises(RuntimeError, match='new task cache'):
        MiningCache.open_or_build(CacheRequest(tmp_path, 'new'), lambda: pytest.fail('rewrote old cache'))
    assert path.read_text() == original


@pytest.mark.parametrize('value', [True, 0, -1, 1.5, '4'])
def test_database_budget_requires_a_positive_integer(value):
    with pytest.raises(ValueError, match='db_max_concurrency'):
        mining._validate_performance_config({'runtime': {'db_max_concurrency': value}})


def test_budget_precheck_reserves_slots_and_restores_context(monkeypatch):
    import betalens.datafeed.config as config
    import betalens.datafeed.readers as readers
    from betalens.datafeed.budget import current_query_gate
    monkeypatch.setattr(config, 'load_subscription_config', lambda: {'backend': 'clickhouse'})
    class Reader:
        def __init__(self, cfg): pass
        def close(self): pass
        def execute(self, sql, params):
            return [{'name': params['a'], 'value': '6' if 'system.settings ' in sql else '12'}]
    monkeypatch.setattr(readers, 'ClickHouseReader', Reader)
    assert current_query_gate() is None
    with mining._mining_query_budget({'runtime': {'db_max_concurrency': 8}}):
        gate = current_query_gate()
        assert all(gate.acquire(block=False) for _ in range(4))
        assert not gate.acquire(block=False)
        for _ in range(4): gate.release()
    assert current_query_gate() is None
