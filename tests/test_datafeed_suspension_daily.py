from copy import deepcopy
import pandas as pd
import pytest
from betalens.datafeed.contracts import digest,VersionConflictError
from betalens.datafeed.suspension_daily import matrix_from_scopes


def packet(events=(),rid='r1',seq=1):
    universe={'complete':True,'securities':{'000001.SZ':{'list_date':'1991-04-03','delist_date':None,'list_status':'L'},
                                         '600001.SH':{'list_date':'2024-01-03','delist_date':None,'list_status':'L'},
                                         '430001.BJ':{'list_date':'2000-01-01','delist_date':'2024-01-02','list_status':'D'}}}
    cal={'days':{'2024-01-02':{'is_open':1}}}
    u,c=digest(universe),digest(cal)
    selector={'market':'CN_A','trade_date':'2024-01-02'}
    return {'scope_id':digest({'module':'suspension','selector':selector}),'selector':selector,
            'format':'suspension-market-day-v3','module':'suspension','complete':True,
            'revision_id':rid,'ingestion_seq':seq,'_manifest_hash':rid+'-hash',
            '_market_evidence':{u:universe,c:cal},
            'evidence':{'event_query_complete':True,'universe_ref':u,'calendar_refs':{'SSE':c,'SZSE':c}},
            'rows':[{'security_code':'000001.SZ','trade_date':'2024-01-02','suspend_type':v} for v in events]}


@pytest.mark.parametrize('events,expected',[((),1),(('R',),1),(('S',),0),(('S','R'),0)])
def test_whole_day_policy_and_listing_boundaries(events,expected):
    result=matrix_from_scopes([packet(events)],['000001.SZ','600001.SH','430001.BJ'],['2024-01-02'])
    assert result.iloc[0].tolist()==[expected,-1,-1]
    assert result.attrs['suspension_lifecycle']['430001.BJ']['delist_date']=='2024-01-02'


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
