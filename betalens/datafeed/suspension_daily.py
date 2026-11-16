"""Verified market-day packets -> vectorized nullable daily state matrices."""
import numpy as np
import pandas as pd
import re

from .contracts import digest, timestamp, local_time, proven, VersionConflictError, PITUnavailableError
from .reference import _documents, load_reference
from .readers import get_reader

FORMAT = 'suspension-market-day-v3'


def market_scopes(reader, days):
    ids=[digest({'module':'suspension','selector':{'market':'CN_A','trade_date':day}}) for day in sorted(set(days))]
    selected=_documents(reader,'reference_scope',[('module','=','suspension'),('scope_id','IN',ids)])
    revisions=sorted({s['revision_id'] for s in selected})
    if not revisions:return []
    return load_reference(reader,'suspension',start=min(days),end=max(days),revision_ids=revisions)


def matrix_from_scopes(scopes, codes, dates, policy='research'):
    instants=[timestamp(v) for v in dates]
    days=[local_time(v).date().isoformat() for v in instants]
    heads={};verified=set();lifecycles={}
    for scope in scopes:
        if scope.get('format') != FORMAT:continue
        rid=scope['revision_id'];pool=scope.get('_market_evidence',{})
        if rid not in verified:
            if any(digest(value)!=ref for ref,value in pool.items()):
                raise VersionConflictError('全市场停牌共享证据哈希不匹配')
            verified.add(rid)
        day=scope['selector']['trade_date']
        if digest({'module':'suspension','selector':scope['selector']})!=scope['scope_id']:
            raise VersionConflictError('全市场停牌日期标识错误')
        old=heads.get(day)
        if old and old['ingestion_seq']==scope['ingestion_seq'] and old['revision_id']!=rid:
            raise VersionConflictError('全市场停牌日期版本冲突')
        if old is None or old['ingestion_seq']<scope['ingestion_seq']:heads[day]=scope
    if codes is None:
        codes=sorted({code for s in heads.values() for code in s['_market_evidence'][s['evidence']['universe_ref']]['securities'] if re.fullmatch(r'\d{6}\.(SH|SZ|BJ)',code)})
    codes=list(dict.fromkeys(codes));positions={c:i for i,c in enumerate(codes)}
    values=np.full((len(days),len(codes)),-128,dtype=np.int8)
    universes={};versions=[];outside_events=[];outside_count=0
    for index,(day,at) in enumerate(zip(days,instants)):
        scope=heads.get(day)
        if not scope or not scope.get('complete') or not scope['evidence'].get('event_query_complete'):continue
        evidence=scope['evidence'];pool=scope['_market_evidence']
        if policy=='strict' and (not proven(evidence.get('availability',{}),at) or not all(proven(r,at) for r in scope['rows'])):continue
        ref=evidence['universe_ref'];universe=pool[ref]
        if not universe.get('complete'):continue
        if ref not in universes:
            life=universe['securities']
            aliases=universe.get('aliases',{})
            selected=[life.get(aliases.get(c,c),{}) if re.fullmatch(r'\d{6}\.(SH|SZ|BJ)',c) else {} for c in codes]
            valid=np.array([bool(r.get('list_status') in {'G','UN'} or r.get('list_date') and (r.get('list_status')!='D' or r.get('delist_date'))) for r in selected])
            listed=np.array([r.get('list_date') or '9999-12-31' for r in selected],dtype='U10')
            delisted=np.array([r.get('delist_date') or '9999-12-31' for r in selected],dtype='U10')
            event_columns={}
            for column,code in enumerate(codes):event_columns.setdefault(aliases.get(code,code),[]).append(column)
            universes[ref]=(valid,listed,delisted,np.array([c.endswith('.SZ') for c in codes]),event_columns)
            lifecycles.update({c:r for c,r in zip(codes,selected) if r.get('list_date')})
        valid,listed,delisted,shenzhen,event_columns=universes[ref]
        outside=valid & ((day<listed)|(day>=delisted))
        values[index,outside]=-1
        active=valid & ~outside
        for exchange,mask in [('SSE',~shenzhen),('SZSE',shenzhen)]:
            cal=pool[evidence['calendar_refs'][exchange]]['days'].get(day)
            if cal and cal.get('is_open')==1:values[index,active & mask]=1
        for row in scope['rows']:
            canonical=universe.get('aliases',{}).get(row['security_code'],row['security_code'])
            columns=event_columns.get(canonical,[])
            if not columns:continue
            if str(row['trade_date'])[:10]!=day or row.get('suspend_type') not in {'S','R'}:
                raise VersionConflictError('停牌记录超出完整日期范围或事件类型无效')
            for column in columns:
                if values[index,column]==-1:
                    # Vendor histories can include NEEQ/B-share periods and
                    # suspension carry-forward on/after the delisting date.
                    # Listing eligibility wins: retain the raw event for audit,
                    # but never turn a nonlisted security into a tradable one.
                    outside_count+=1
                    if len(outside_events)<100:outside_events.append({'code':codes[column],'date':day,'reason':'event_outside_a_share_listing'})
                    continue
                if row['suspend_type']=='S' and values[index,column]!=-128:values[index,column]=0
        versions.append((scope['revision_id'],scope['_manifest_hash']))
    result=pd.DataFrame({code:pd.arrays.IntegerArray(values[:,j].copy(),values[:,j]==-128) for j,code in enumerate(codes)},
                        index=pd.DatetimeIndex([local_time(v) for v in instants],name='datetime'))
    result.attrs.update(reference_versions=sorted(set(versions)),pit_policy=policy,
                        suspension_lifecycle=lifecycles,granularity='day',suspension_policy='any_suspension',calendar_basis={'BSE':'reference_SSE'},
                        identity_exclusions=sorted({code for scope in heads.values() for code in scope['_market_evidence'][scope['evidence']['universe_ref']].get('unresolved_source_codes',{})}))
    result.attrs.update(listing_event_exclusion_count=outside_count,listing_event_exclusions=outside_events)
    return result


def daily_status(source,codes,dates):
    if isinstance(dates,str) or dates is None:raise ValueError('dates 必须是列表')
    if isinstance(codes,str):raise ValueError('codes 必须是列表')
    dates=list(dates)
    if not dates or codes==[]:
        return pd.DataFrame(index=pd.DatetimeIndex([local_time(timestamp(v)) for v in dates],name='datetime'),columns=codes or [],dtype='Int8')
    reader=get_reader(source)
    days=[local_time(timestamp(v)).date().isoformat() for v in dates]
    with reader.snapshot():
        scopes=market_scopes(reader,days)
        known={s['selector']['trade_date'] for s in scopes if s.get('format')==FORMAT and s.get('complete')}
        policy=getattr(source,'pit_policy','research')
        if set(days)<=known and policy!='strict':
            result=matrix_from_scopes(scopes,codes,dates,policy)
        else:
            # Transitional reads still honor previously published, fully
            # evidenced per-security daily/range scopes. No quote inference.
            legacy=load_reference(reader,'suspension',codes=codes,start=min(days),end=max(days))
            result=legacy_matrix(legacy,codes,dates,policy)
    return result


def legacy_matrix(scopes,codes,dates,policy):
    from .suspension import SuspensionScopes
    if codes is None:
        codes=sorted({s['selector']['security_code'] for s in scopes if s['selector'].get('security_code') and re.fullmatch(r'\d{6}\.(SH|SZ|BJ)',s['selector']['security_code'])} |
                     {code for s in scopes if s.get('_market_evidence') for code in s['_market_evidence'][s['evidence']['universe_ref']]['securities'] if re.fullmatch(r'\d{6}\.(SH|SZ|BJ)',code)})
        if not codes:raise PITUnavailableError('缺少可信完整停牌覆盖凭证')
    codes=list(dict.fromkeys(codes));index=SuspensionScopes(scopes)
    result=pd.DataFrame(pd.NA,index=pd.DatetimeIndex([local_time(timestamp(v)) for v in dates],name='datetime'),columns=codes,dtype='Int8')
    life={}
    for at in result.index:
        day=at.date().isoformat()
        for code in codes:
            scope=index.at(code,timestamp(at),policy)
            if not scope:continue
            evidence=scope.get('evidence',{});record=evidence.get('lifecycle') or {};calendar=evidence.get('calendar') or {}
            if not record.get('complete') or policy=='strict' and not proven(record,timestamp(at)):continue
            life[code]=record
            if record.get('list_date') and day<record['list_date'] or record.get('delist_date') and day>=record['delist_date']:
                result.at[at,code]=-1;continue
            if not calendar.get('complete') or len(calendar.get('rows',[]))!=1 or calendar['rows'][0].get('is_open')!=1:continue
            if policy=='strict' and not proven(calendar['rows'][0],timestamp(at)):continue
            if not evidence.get('event_query_complete') or any(r.get('suspend_type') not in {'S','R'} for r in scope['rows']):continue
            result.at[at,code]=0 if any(r.get('suspend_type')=='S' for r in scope['rows']) else 1
    result.attrs.update(suspension_lifecycle=life,granularity='day',pit_policy=policy,
                        suspension_policy='any_suspension',reference_versions=sorted({(s['revision_id'],s['_manifest_hash']) for s in scopes}))
    return result
