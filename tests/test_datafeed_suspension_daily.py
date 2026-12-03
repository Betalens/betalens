from copy import deepcopy
import pandas as pd
import pytest
from betalens.datafeed.contracts import digest,VersionConflictError
from betalens.datafeed.suspension_daily import daily_status, matrix_from_scopes


def packet(events=(),rid='r1',seq=1,day='2024-01-02'):
    universe={'complete':True,'securities':{'000001.SZ':{'list_date':'1991-04-03','delist_date':None,'list_status':'L'},
                                         '600001.SH':{'list_date':'2024-01-03','delist_date':None,'list_status':'L'},
                                         '430001.BJ':{'list_date':'2000-01-01','delist_date':'2024-01-02','list_status':'D'}}}
    cal={'days':{day:{'is_open':1}}}
    u,c=digest(universe),digest(cal)
    selector={'market':'CN_A','trade_date':day}
    return {'scope_id':digest({'module':'suspension','selector':selector}),'selector':selector,
            'format':'suspension-market-day-v3','module':'suspension','complete':True,
            'revision_id':rid,'ingestion_seq':seq,'_manifest_hash':rid+'-hash',
            '_market_evidence':{u:universe,c:cal},
            'evidence':{'event_query_complete':True,'universe_ref':u,'calendar_refs':{'SSE':c,'SZSE':c}},
            'rows':[{'security_code':'000001.SZ','trade_date':day,'suspend_type':v} for v in events]}


@pytest.mark.parametrize('events,expected',[((),1),(('R',),1),(('S',),0),(('S','R'),0)])
def test_whole_day_policy_and_listing_boundaries(events,expected):
    result=matrix_from_scopes([packet(events)],['000001.SZ','600001.SH','430001.BJ'],['2024-01-02'])
    assert result.iloc[0].tolist()==[expected,-1,-1]
    assert result.attrs['suspension_lifecycle']['430001.BJ']['delist_date']=='2024-01-02'


def test_official_listing_pause_exit_metadata_respects_research_availability():
    p=packet(('S',))
    event=dict(code='000001.SZ',event_type='listing_paused',effective_from='2024-01-02',
               research_available_from='2024-01-03T00:00:00+08:00',document_sha256='a'*64)
    p['evidence']['listing_pause_events']=[event]
    before=matrix_from_scopes([p],['000001.SZ'],['2024-01-02'])
    assert before.attrs['listing_pause_events']==[]
    event['research_available_from']='2024-01-02T00:00:00+08:00'
    actual=matrix_from_scopes([p],['000001.SZ'],['2024-01-02'])
    assert actual.attrs['listing_pause_events']==[event]


def test_zero_revision_replaces_suspension_and_revoke_reveals_previous():
    old=packet(('S',));new=packet((),rid='r2',seq=2)
    assert matrix_from_scopes([old,new],['000001.SZ'],['2024-01-02']).iat[0,0]==1
    assert matrix_from_scopes([old],['000001.SZ'],['2024-01-02']).iat[0,0]==0


def test_missing_day_and_strict_availability_remain_unknown():
    result=matrix_from_scopes([packet()],['000001.SZ'],['2024-01-02','2024-01-03'])
    assert result.iat[0,0]==1 and pd.isna(result.iat[1,0])
    assert matrix_from_scopes([packet()],['000001.SZ'],['2024-01-02'],policy='strict').isna().all().all()


def test_tampered_shared_evidence_is_rejected():
    p=packet();key=p['evidence']['universe_ref'];p['_market_evidence'][key]['complete']=False
    with pytest.raises(VersionConflictError,match='哈希'):matrix_from_scopes([p],['000001.SZ'],['2024-01-02'])


@pytest.mark.parametrize('listed,expected',[('2020-07-27',0),('2024-01-03',-1)])
def test_verified_bse_aliases_and_prelisting_neeq_events(listed,expected):
    p=packet();key=p['evidence']['universe_ref'];u=p['_market_evidence'].pop(key)
    u['securities']['920879.BJ']={'list_date':listed,'delist_date':None,'list_status':'L'}
    u['aliases']={'830879.BJ':'920879.BJ'}
    key=digest(u);p['_market_evidence'][key]=u;p['evidence']['universe_ref']=key
    p['rows']=[{'security_code':'830879.BJ','trade_date':'2024-01-02','suspend_type':'S'}]
    actual=matrix_from_scopes([p],['830879.BJ','920879.BJ'],['2024-01-02'])
    assert actual.iloc[0].tolist()==[expected,expected]


def test_confirmed_unlisted_snapshot_does_not_become_a_status_gap():
    p=packet();key=p['evidence']['universe_ref'];u=p['_market_evidence'].pop(key)
    u['securities']['688845.SH']={'list_date':None,'delist_date':None,'list_status':'UN'}
    key=digest(u);p['_market_evidence'][key]=u;p['evidence']['universe_ref']=key
    assert matrix_from_scopes([p],['688845.SH'],['2024-01-02']).iat[0,0]==-1


@pytest.mark.parametrize('code',['600001.SH','430001.BJ'])
def test_source_suspension_outside_listing_remains_ineligible(code):
    p=packet();p['rows']=[{'security_code':code,'trade_date':'2024-01-02','suspend_type':'S'}]
    result=matrix_from_scopes([p],[code],['2024-01-02'])
    assert result.iat[0,0]==-1
    assert result.attrs['listing_event_exclusion_count']==1
    assert result.attrs['listing_event_exclusions'][0]['code']==code
    assert p['rows'][0]['security_code']==code


@pytest.mark.parametrize('legacy', [False, True])
def test_daily_api_requires_valid_quote_only_for_normal_candidates(monkeypatch, legacy):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from betalens.datafeed import suspension_daily

    p = packet()
    key = p['evidence']['universe_ref']
    universe = p['_market_evidence'].pop(key)
    active = universe['securities']['000001.SZ']
    universe['securities'].update({code: active for code in ('000002.SZ', '000003.SZ', '000004.SZ')})
    key = digest(universe)
    p['_market_evidence'][key] = universe
    p['evidence']['universe_ref'] = key
    p['rows'] = [{'security_code': '000004.SZ', 'trade_date': '2024-01-02', 'suspend_type': 'S'}]
    monkeypatch.setattr(suspension_daily, 'market_scopes', lambda *args: [] if legacy else [p])
    monkeypatch.setattr(suspension_daily, 'load_reference', lambda *args, **kwargs: [p])
    source = SimpleNamespace(_reader=SimpleNamespace(snapshot=nullcontext), pit_policy='research')
    day = pd.Timestamp('2024-01-02')

    def quotes(source, table, codes, start, end, metrics, **kwargs):
        assert table == 'market_daily_raw' and kwargs['filters'] == {'asset_type': 'stock'}
        assert codes == ['000001.SZ', '000002.SZ', '000003.SZ']
        return {'close': pd.DataFrame({'000001.SZ': [12.0], '000003.SZ': [0.0]}, index=[day])}

    monkeypatch.setattr('betalens.datafeed.daily.query_daily_market', quotes)
    codes = ['000001.SZ', '000002.SZ', '000003.SZ', '000004.SZ', '600001.SH', '430001.BJ']
    result = daily_status(source, codes, [day])
    assert result.loc[day].fillna(-99).tolist() == [1, -99, -99, 0, -1, -1]
    assert result.attrs['quote_gap_count'] == 2
    assert result.attrs['reference_gap_count'] == 0


@pytest.mark.parametrize('lifecycle,expected', [
    ({'list_status': 'L'}, None),
    ({'list_date': '2020-01-01', 'list_status': 'D'}, None),
    ({'list_date': '2020-01-01', 'delist_date': '2024-01-03', 'list_status': 'D'}, 1),
    ({'list_date': '2020-01-01', 'delist_date': '2024-01-02', 'list_status': 'D'}, -1),
])
def test_legacy_daily_listing_requires_known_boundaries(lifecycle, expected):
    from betalens.datafeed.suspension_daily import legacy_matrix

    code, day = '000001.SZ', '2024-01-02'
    scope = {'selector': {'security_code': code, 'trade_date': day}, 'complete': True,
             'revision_id': 'r1', 'ingestion_seq': 1, '_manifest_hash': 'r1-hash', 'rows': [],
             'evidence': {'event_query_complete': True, 'lifecycle': {'complete': True, **lifecycle},
                          'calendar': {'complete': True, 'rows': [{'is_open': 1}]}}}
    status = legacy_matrix([scope], [code], [day], 'research').iat[0, 0]
    if expected is None:
        assert pd.isna(status)
    else:
        assert status == expected


@pytest.mark.parametrize('timing,classification,next_open_dates', [
    (None, 'missing', None),
    ('09:30-15:00', 'full_session', None),
    ('09:30-10:30', 'partial', None),
    ('10:30:00-', 'open_ended', None),
    ('09:33-09:43,11:10-11:10', 'partially_invalid', None),
    ('13:00-09:30', 'cross_session_unresolved', None),
    ('13:00-09:30', 'cross_session', {'2024-01-02': '2024-01-03'}),
])
def test_suspension_event_timing_is_parsed_without_changing_execution_barrier(
        timing, classification, next_open_dates):
    from betalens.datafeed.suspension_daily import suspension_event_details

    day = '2024-01-02'
    p = packet(day=day)
    p['rows'] = [{'security_code': '000001.SZ', 'trade_date': day,
                  'suspend_type': 'S', 'suspend_timing': timing}]
    details = suspension_event_details([p], ['000001.SZ'], [day],
                                       next_open_dates=next_open_dates)

    assert details.timing_classification.tolist() == [classification]
    assert details.execution_status.tolist() == [0]
    assert details.status_basis.tolist() == ['source_suspension_event']


def test_missing_quote_can_be_explicitly_inferred_nontradable_without_security_rules(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from betalens.datafeed import suspension_daily

    day = '2024-01-02'
    p = packet(day=day)
    monkeypatch.setattr(suspension_daily, 'market_scopes', lambda *args: [p])
    source = SimpleNamespace(_reader=SimpleNamespace(snapshot=nullcontext), pit_policy='research')
    monkeypatch.setattr('betalens.datafeed.daily.query_daily_market', lambda *args, **kwargs: {
        'close': pd.DataFrame(index=pd.DatetimeIndex([pd.Timestamp(day)], name='trade_date'))
    })

    result = daily_status(source, ['000001.SZ'], [day], missing_quote_policy='nontradable')

    assert result.iat[0, 0] == 0
    assert result.attrs['quote_gap_count'] == 1
    assert result.attrs['nontradable_inference_count'] == 1
    assert result.attrs['nontradable_inference_basis'] == 'listed_open_day_without_valid_close'
    assert result.attrs['nontradable_inferences'] == [{
        'code': '000001.SZ', 'trade_date': pd.Timestamp(day), 'status': 0,
        'basis': 'listed_open_day_without_valid_close'}]


def test_strict_pit_does_not_allow_missing_quote_inference(monkeypatch):
    from betalens.datafeed.suspension_daily import _require_daily_quotes

    status = pd.DataFrame({'000001.SZ': pd.array([1], dtype='Int8')},
                          index=pd.DatetimeIndex(['2024-01-02']))
    with pytest.raises(ValueError, match='strict PIT'):
        _require_daily_quotes(None, status, 'strict', 'nontradable')


def test_event_timing_keeps_raw_value_and_coverage_for_legacy_and_compact_sources():
    from betalens.datafeed.suspension_daily import suspension_event_details

    day = '2024-01-02'
    compact = packet(day=day)
    compact['rows'] = [{'security_code': '000001.SZ', 'trade_date': day,
                        'suspend_type': 'S', 'suspend_timing': 'not a time'}]
    legacy = {'selector': {'security_code': '000001.SZ', 'trade_date': day},
              'complete': True, 'revision_id': 'legacy', 'ingestion_seq': 1,
              '_manifest_hash': 'legacy-hash', 'rows': [
                  {'security_code': '000001.SZ', 'trade_date': day,
                   'suspend_type': 'S', 'suspend_timing': 'not a time'}],
              'evidence': {'event_query_complete': True,
                           'availability': {'available_at': '2024-01-03T00:00:00+00:00',
                                            'availability_basis': 'source_version_publication_time',
                                            'data_quality_status': 'accepted'}}}

    compact_result = suspension_event_details([compact], ['000001.SZ'], [day])
    legacy_result = suspension_event_details([legacy], ['000001.SZ'], [day])

    assert compact_result.raw_timing.tolist() == ['not a time']
    assert legacy_result.raw_timing.tolist() == ['not a time']
    assert compact_result.timing_classification.tolist() == ['invalid']
    assert legacy_result.timing_classification.tolist() == ['invalid']


def test_datafeed_exposes_verified_suspension_event_details(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from betalens.datafeed import Datafeed
    from betalens.datafeed import suspension_daily

    day = '2024-01-02'
    p = packet(day=day)
    p['rows'] = [{'security_code': '000001.SZ', 'trade_date': day,
                  'suspend_type': 'S', 'suspend_timing': '09:30-10:30'}]
    monkeypatch.setattr(suspension_daily, 'market_scopes', lambda *args: [p])
    data = Datafeed.__new__(Datafeed)
    data.sheet = 'stock_suspension_intervals_versions'
    data.pit_policy = 'research'
    data._reader = SimpleNamespace(snapshot=nullcontext)

    result = data.query_suspension_events(['000001.SZ'], [day])

    assert result[['raw_timing', 'timing_classification', 'execution_status']].to_dict('records') == [{
        'raw_timing': '09:30-10:30', 'timing_classification': 'partial', 'execution_status': 0}]
