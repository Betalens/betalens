from concurrent.futures import ProcessPoolExecutor
from datetime import date
from decimal import Decimal
import multiprocessing as mp
import time

import pandas as pd
import pytest
import requests

from betalens.datafeed import DatafeedError
from betalens.datafeed.budget import query_budget
from betalens.datafeed.daily import query_daily_market, market_windows
from betalens.datafeed import readers
from datafeed_support import MARKET_TYPES, market_reader, quote


CONFIG = {"url": "http://localhost:8123", "database": "test", "user": "test", "statement_timeout_ms": 1000}


def response(body='{"n":1}\n', status=200, headers=None):
    result = requests.Response()
    result.status_code = status
    result._content = body.encode()
    result.headers.update(headers or {})
    return result


def test_prewhere_is_layout_checked_parameterized_and_keeps_mutable_filters_after_final(monkeypatch):
    reader = readers.ClickHouseReader(CONFIG)
    reader._columns['market_daily_post_adjusted'] = MARKET_TYPES
    calls = []
    def execute(sql, params):
        calls.append((sql, params))
        return [{"engine": "ReplacingMergeTree", "sorting_key": "asset_type, security_code, trade_date"}]
    monkeypatch.setattr(reader, 'execute', execute)
    filters = [('security_code', 'IN', ["A' OR 1=1"]), ('trade_date', '>=', date(2025, 1, 1)),
               ('close', '>=', 10), ('available_at', '<=', '2025-01-03')]
    sql, params = readers.select_sql(reader, 'market_daily_post_adjusted', ['close'], filters)
    assert ' FINAL PREWHERE ' in sql
    early, late = sql.split(' PREWHERE ')[1].split(' WHERE ')
    assert '`security_code` IN' in early and '`trade_date` >=' in early
    assert '`close` >=' in late and '`available_at` <=' in late
    assert 'event_date' not in sql and "A' OR" not in sql
    assert params['p0'] == "A' OR 1=1"
    readers.select_sql(reader, 'market_daily_post_adjusted', ['close'], filters)
    assert len(calls) == 1


@pytest.mark.parametrize('layout', [[], [{"engine": "MergeTree", "sorting_key": "asset_type, security_code, trade_date"}],
                                      [{"engine": "ReplacingMergeTree", "sorting_key": "security_code, trade_date"}]])
def test_unrecognized_layout_retains_where(monkeypatch, layout):
    reader = readers.ClickHouseReader(CONFIG)
    reader._columns['market_daily_raw'] = MARKET_TYPES
    monkeypatch.setattr(reader, 'execute', lambda *args: layout)
    sql, _ = readers.select_sql(reader, 'market_daily_raw', ['close'], [('security_code', '=', 'A')])
    assert ' FINAL WHERE ' in sql and 'PREWHERE' not in sql


def test_denied_layout_probe_falls_back_once(monkeypatch):
    reader = readers.ClickHouseReader(CONFIG)
    count = []
    def denied(*args):
        count.append(1)
        raise DatafeedError('denied', category='server')
    monkeypatch.setattr(reader, 'execute', denied)
    assert reader.prewhere_columns('market_daily_raw') == ()
    assert reader.prewhere_columns('market_daily_raw') == ()
    assert reader.prewhere_columns('fundamental_periodic') == ()
    assert len(count) == 1


def test_small_cross_year_query_keeps_rows_with_different_event_dates():
    reader = market_reader([quote(at='2024-12-31 15:00', event_date=date(2023, 1, 1)),
                            quote(at='2025-01-02 15:00', value=20)])
    reader.backend = 'clickhouse'
    result = query_daily_market(reader, 'market_daily_post_adjusted', ['A'], '2024-12-31', '2025-01-02')
    assert result['close']['A'].tolist() == [10, 20]
    assert reader.calls == ['market_daily_post_adjusted']
    reader.backend = 'postgres'
    reader.calls.clear()
    pd.testing.assert_frame_equal(result['close'], query_daily_market(reader, 'market_daily_post_adjusted', ['A'], '2024-12-31', '2025-01-02')['close'])
    assert len(reader.calls) == 2


def test_large_unknown_and_non_market_requests_keep_year_bounds():
    reader = market_reader()
    reader.backend = 'clickhouse'
    for table, codes in [('market_daily_raw', None), ('other', ['A']), ('market_daily_raw', [str(n) for n in range(1000)])]:
        assert len(market_windows(reader, table, codes, '2024-12-31', '2025-12-31', list(MARKET_TYPES))) == 2


def test_temporal_cache_is_per_conversion_and_preserves_decimal_and_utc(monkeypatch):
    reader = readers.ClickHouseReader(CONFIG)
    reader._columns['x'] = {'a': 'timestamp', 'b': 'timestamp', 'd': 'date', 'n': 'numeric', 'i': 'integer'}
    original, calls = readers.timestamp, []
    def parse(value, **kwargs):
        calls.append(value)
        return original(value, **kwargs)
    monkeypatch.setattr(readers, 'timestamp', parse)
    def rows():
        return [dict(a='2025-01-01 01:00:00.123456', b='2025-01-01 01:00:00.123456',
                     d='2025-01-01', n='123456789.123456789', i='9223372036854775807') for _ in range(10)]
    result = readers.typed_rows(reader, 'x', rows())
    assert len(calls) == 1
    assert result[0]['n'] == Decimal('123456789.123456789')
    assert result[0]['a'].microsecond == 123456 and str(result[0]['a'].tzinfo) == 'UTC'
    assert result[0]['i'] == 9223372036854775807
    readers.typed_rows(reader, 'x', rows())
    assert len(calls) == 2
    with pytest.raises(ValueError):
        readers.typed_rows(reader, 'x', [{'a': '2025-01-01T00:00:00.123456789'}])


@pytest.mark.parametrize('answer,category,code', [
    (response('Code: 202. PRIVATE PASSWORD PARAMETER', 500), 'quota', 202),
    (response('PRIVATE', 500, {'X-ClickHouse-Exception-Code': '159'}), 'timeout', 159),
    (response('PRIVATE', 403), 'server', None),
    (response('PRIVATE'), 'parse', None),
    (requests.Timeout('PRIVATE'), 'timeout', None),
    (requests.ConnectionError('PRIVATE'), 'connection', None),
])
def test_errors_preserve_safe_context_and_do_not_retry(monkeypatch, answer, category, code):
    reader = readers.ClickHouseReader(CONFIG)
    calls = []
    def post(*args, **kwargs):
        calls.append(kwargs)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(reader.session, 'post', post)
    gate = mp.get_context().BoundedSemaphore(1)
    with query_budget(gate), pytest.raises(DatafeedError) as error:
        reader.execute('SELECT {v:String}', {'v': 'PRIVATE'})
    assert error.value.category == category and error.value.server_code == code
    assert error.value.query_id == calls[0]['params']['query_id']
    assert error.value.backend == 'clickhouse' and 'PRIVATE' not in str(error.value)
    assert len(calls) == 1 and gate.acquire(block=False)
    gate.release()


def test_queue_timeout_never_sends_request(monkeypatch):
    reader = readers.ClickHouseReader(CONFIG)
    class Full:
        def acquire(self, **kwargs): return False
    monkeypatch.setattr(reader.session, 'post', lambda *a, **k: pytest.fail('request without a slot'))
    with query_budget(Full()), pytest.raises(DatafeedError) as error:
        reader.execute('SELECT 1')
    assert error.value.category == 'queue_timeout'


def _process_query(gate, active, peak, lock):
    reader = readers.ClickHouseReader(CONFIG)
    def post(*args, **kwargs):
        with lock:
            active.value += 1
            peak.value = max(peak.value, active.value)
        try:
            time.sleep(.03)
            return response()
        finally:
            with lock:
                active.value -= 1
    reader.session.post = post
    with query_budget(gate):
        result = reader.execute('SELECT 1')
    reader.close()
    return result


def test_http_budget_is_shared_across_spawned_processes():
    context = mp.get_context('spawn')
    gate, active, peak, lock = context.BoundedSemaphore(2), context.Value('i', 0), context.Value('i', 0), context.Lock()
    # Pass synchronization objects through initializer, as mining does.
    with ProcessPoolExecutor(4, mp_context=context, initializer=_init_process_probe,
                             initargs=(gate, active, peak, lock)) as executor:
        assert all(value == [{'n': 1}] for value in executor.map(_run_process_probe, range(12)))
    assert 1 <= peak.value <= 2 and active.value == 0


def _init_process_probe(*args):
    global _PROCESS_PROBE
    _PROCESS_PROBE = args


def _run_process_probe(_):
    return _process_query(*_PROCESS_PROBE)
