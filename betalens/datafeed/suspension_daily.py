"""Verified market-day packets -> vectorized nullable daily state matrices."""
from datetime import time
import numpy as np
import pandas as pd
import re

from .contracts import digest, timestamp, local_time, proven, VersionConflictError, PITUnavailableError
from .reference import _documents, load_reference
from .readers import get_reader

FORMAT = 'suspension-market-day-v3'
QUOTE_TABLE = 'market_daily_raw'
CN_A_SESSIONS = ((time(9, 30), time(11, 30)), (time(13, 0), time(15, 0)))
_TIMING_PART = re.compile(
    r'(?P<start>\d{1,2}:\d{2}(?::\d{2})?)-(?P<end>\d{1,2}:\d{2}(?::\d{2})?)?'
)


def _clock(day, value):
    parsed = time.fromisoformat(value)
    return pd.Timestamp(day) + pd.Timedelta(hours=parsed.hour, minutes=parsed.minute,
                                           seconds=parsed.second, microseconds=parsed.microsecond)


def _covers(start, end, intervals):
    cursor = start
    for left, right in sorted((max(start, lo), min(end, hi)) for lo, hi in intervals if hi > start and lo < end):
        if left > cursor:
            return False
        cursor = max(cursor, right)
        if cursor >= end:
            return True
    return cursor >= end


def parse_suspension_timing(timing, trade_date, *, next_open_date=None, sessions=CN_A_SESSIONS):
    """Parse source timing without treating missing or malformed times as all-day.

    Open-ended intervals are bounded to the current session for this day's
    projection and retain an explicit continuation flag. A reversed interval
    is considered cross-session only when the next exchange-open date is known.
    """
    day = local_time(timestamp(trade_date)).date().isoformat()
    raw = '' if timing is None else str(timing).strip()
    result = {'raw_timing': raw or None, 'classification': 'missing' if not raw else None,
              'intervals': [], 'issues': [], 'continuation_unknown': False}
    if not raw:
        return result

    cross_session = False
    open_ended = False
    parts = raw.split(',')
    for part in parts:
        match = _TIMING_PART.fullmatch(part.strip())
        if not match:
            result['issues'].append({'segment': part, 'reason': 'unrecognized_format'})
            continue
        try:
            start = _clock(day, match['start'])
            if match['end']:
                end = _clock(day, match['end'])
            else:
                end = _clock(day, '15:00')
                if start >= end:
                    raise ValueError('open interval starts outside the trading session')
                open_ended = True
                result['continuation_unknown'] = True
        except (ValueError, TypeError):
            result['issues'].append({'segment': part, 'reason': 'invalid_clock'})
            continue

        if match['end'] and end < start:
            if next_open_date is None:
                cross_session = True
                result['issues'].append({'segment': part, 'reason': 'next_open_date_required'})
                continue
            try:
                next_day = local_time(timestamp(next_open_date)).date().isoformat()
                end = _clock(next_day, match['end'])
            except (ValueError, TypeError):
                result['issues'].append({'segment': part, 'reason': 'invalid_next_open_date'})
                continue
            cross_session = True
        if end <= start:
            result['issues'].append({'segment': part, 'reason': 'non_positive_duration'})
            continue
        result['intervals'].append({'start_at': start, 'end_at': end,
                                    'end_inferred': not bool(match['end'])})

    if result['issues'] and result['intervals']:
        result['classification'] = 'partially_invalid'
    elif result['issues']:
        result['classification'] = 'cross_session_unresolved' if cross_session else 'invalid'
    elif cross_session:
        result['classification'] = 'cross_session'
    elif open_ended:
        result['classification'] = 'open_ended'
    else:
        session_bounds = [(_clock(day, lo.isoformat()), _clock(day, hi.isoformat())) for lo, hi in sessions]
        intervals = [(item['start_at'], item['end_at']) for item in result['intervals']]
        result['classification'] = (
            'full_session' if all(_covers(start, end, intervals) for start, end in session_bounds)
            else 'partial'
        )
    return result


def suspension_event_details(scopes, codes, dates, *, policy='research', next_open_dates=None):
    """Return source events with normalized timing and explicit inference quality.

    A suspension event always blocks daily execution. Timing parsing describes
    the source interval; it never overrides the event based on a daily bar's
    aggregate volume.
    """
    from .suspension import SuspensionScopes

    requested_days = [local_time(timestamp(value)).date().isoformat() for value in dates]
    requested_codes = None if codes is None else list(dict.fromkeys(codes))
    heads = {}
    for scope in scopes:
        if scope.get('format') != FORMAT:
            continue
        day = scope.get('selector', {}).get('trade_date')
        if day not in requested_days or not scope.get('complete'):
            continue
        old = heads.get(day)
        if old is None or old.get('ingestion_seq', 0) < scope.get('ingestion_seq', 0):
            heads[day] = scope

    index = SuspensionScopes(scopes)
    if requested_codes is None:
        found = set()
        for scope in scopes:
            if scope.get('format') == FORMAT:
                evidence = scope.get('evidence', {})
                universe = scope.get('_market_evidence', {}).get(evidence.get('universe_ref'), {})
                found.update(universe.get('securities', {}))
                found.update(universe.get('aliases', {}))
            else:
                code = scope.get('selector', {}).get('security_code')
                if code:
                    found.add(code)
        requested_codes = sorted(found)

    records = []
    coverage = {}
    seen = set()
    for day in requested_days:
        next_open = (next_open_dates or {}).get(day)
        at = pd.Timestamp(day)
        for code in requested_codes:
            scope = index.at(code, at, policy)
            if not scope:
                continue
            evidence = scope.get('evidence', {})
            complete = bool(evidence.get('event_query_complete'))
            coverage[(day, code)] = complete
            if not complete:
                continue
            for event in scope.get('rows', []):
                if policy == 'strict' and not proven(event, at):
                    continue
                key = (code, day, event.get('suspend_type'), event.get('suspend_timing'), scope.get('revision_id'))
                if key in seen:
                    continue
                seen.add(key)
                parsed = parse_suspension_timing(
                    event.get('suspend_timing'), day, next_open_date=next_open,
                )
                records.append({
                    'code': code,
                    'trade_date': pd.Timestamp(day),
                    'suspend_type': event.get('suspend_type'),
                    'raw_timing': parsed['raw_timing'],
                    'timing_classification': parsed['classification'],
                    'intervals': parsed['intervals'],
                    'timing_issues': parsed['issues'],
                    'continuation_unknown': parsed['continuation_unknown'],
                    'execution_status': 0 if event.get('suspend_type') == 'S' else pd.NA,
                    'status_basis': 'source_suspension_event' if event.get('suspend_type') == 'S' else 'source_resume_event',
                    'revision_id': scope.get('revision_id'),
                })

    columns = ['code', 'trade_date', 'suspend_type', 'raw_timing', 'timing_classification',
               'intervals', 'timing_issues', 'continuation_unknown', 'execution_status',
               'status_basis', 'revision_id']
    result = pd.DataFrame.from_records(records, columns=columns)
    result.attrs.update(event_query_coverage=coverage, pit_policy=policy,
                        daily_policy='any_suspension_blocks_execution')
    return result


def market_scopes(reader, days):
    ids=[digest({'module':'suspension','selector':{'market':'CN_A','trade_date':day}}) for day in sorted(set(days))]
    selected=_documents(reader,'reference_scope',[('module','=','suspension'),('scope_id','IN',ids)])
    revisions=sorted({s['revision_id'] for s in selected})
    if not revisions:return []
    return load_reference(reader,'suspension',start=min(days),end=max(days),revision_ids=revisions)


def matrix_from_scopes(scopes, codes, dates, policy='research'):
    """Resolve suspension reference evidence; 1 is a candidate pending a quote."""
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
    universes={};versions=[];outside_events=[];outside_count=0;listing_pauses={}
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
        for event in evidence.get('listing_pause_events', []):
            if event.get('code') not in positions:
                continue
            if event.get('event_type') != 'listing_paused' or not re.fullmatch(r'[a-f0-9]{64}', event.get('document_sha256', '')):
                raise VersionConflictError('暂停上市公告观测凭证无效')
            available = timestamp(event['research_available_from'])
            if policy == 'research' and available <= at:
                key = (event['code'], event['effective_from'], event['document_sha256'])
                if key in listing_pauses and listing_pauses[key] != event:
                    raise VersionConflictError('暂停上市公告观测版本冲突')
                listing_pauses[key] = event
        versions.append((scope['revision_id'],scope['_manifest_hash']))
    result=pd.DataFrame({code:pd.arrays.IntegerArray(values[:,j].copy(),values[:,j]==-128) for j,code in enumerate(codes)},
                        index=pd.DatetimeIndex([local_time(v) for v in instants],name='datetime'))
    result.attrs.update(reference_versions=sorted(set(versions)),pit_policy=policy,
                        suspension_lifecycle=lifecycles,granularity='day',suspension_policy='any_suspension',calendar_basis={'BSE':'reference_SSE'},
                        identity_exclusions=sorted({code for scope in heads.values() for code in scope['_market_evidence'][scope['evidence']['universe_ref']].get('unresolved_source_codes',{})}))
    result.attrs.update(listing_event_exclusion_count=outside_count,listing_event_exclusions=outside_events)
    result.attrs['listing_pause_events'] = list(listing_pauses.values())
    return result


def _require_daily_quotes(source, status, policy, missing_quote_policy='unknown'):
    if missing_quote_policy not in {'unknown', 'nontradable'}:
        raise ValueError("missing_quote_policy 须为 'unknown' 或 'nontradable'")
    if policy == 'strict' and missing_quote_policy != 'unknown':
        raise ValueError("strict PIT 下 missing_quote_policy 只能为 'unknown'")
    from .daily import query_daily_market

    candidates = status.eq(1).to_numpy(dtype=bool, na_value=False)
    missing = np.zeros_like(candidates)
    days = status.index.normalize()
    rows = np.flatnonzero(candidates.any(axis=1))
    # Cap the largest intermediate quote panel; dates in strict mode have
    # separate cutoffs so a later disclosure cannot confirm an earlier cell.
    if policy == 'strict':
        blocks = (rows[status.index[rows] == at] for at in status.index[rows].unique())
    else:
        blocks = (rows[i:i + 40] for i in range(0, len(rows), 40))
    for block in blocks:
        columns = np.flatnonzero(candidates[block].any(axis=0))
        codes = status.columns[columns]
        wanted = days[block]
        quote = query_daily_market(source, QUOTE_TABLE, list(codes), wanted.min(), wanted.max(),
                                   ('close',), filters={'asset_type': 'stock'},
                                   as_of=status.index[block[0]] if policy == 'strict' else None)['close']
        close = quote.reindex(index=wanted, columns=codes).to_numpy(dtype=float, na_value=np.nan)
        ix = np.ix_(block, columns)
        missing[ix] = candidates[ix] & (~np.isfinite(close) | (close <= 0))
    result = status.mask(missing) if missing_quote_policy == 'unknown' else status.mask(missing, 0)
    inferred = [
        {'code': status.columns[column], 'trade_date': days[row],
         'status': 0, 'basis': 'listed_open_day_without_valid_close'}
        for row, column in zip(*np.where(missing))
    ] if missing_quote_policy == 'nontradable' else []
    result.attrs.update(quote_evidence_table=QUOTE_TABLE, quote_gap_count=int(missing.sum()),
                        reference_gap_count=int(status.isna().to_numpy().sum()),
                        missing_quote_policy=missing_quote_policy,
                        nontradable_inference_count=int(missing.sum()) if missing_quote_policy == 'nontradable' else 0,
                        nontradable_inference_basis='listed_open_day_without_valid_close' if missing_quote_policy == 'nontradable' else None,
                        nontradable_inferences=inferred)
    return result


def daily_status(source,codes,dates, *, missing_quote_policy='unknown'):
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
            # evidenced per-security daily/range scopes.
            legacy=load_reference(reader,'suspension',codes=codes,start=min(days),end=max(days))
            result=legacy_matrix(legacy,codes,dates,policy)
        return _require_daily_quotes(source, result, policy, missing_quote_policy)


def query_suspension_events(source, codes, dates, *, next_open_dates=None):
    """Read verified source events and parse their intraday timing fields."""
    if isinstance(dates, str) or dates is None:
        raise ValueError('dates 必须是列表')
    if isinstance(codes, str):
        raise ValueError('codes 必须是列表')
    dates = list(dates)
    if not dates:
        return suspension_event_details([], codes, dates, policy=getattr(source, 'pit_policy', 'research'))
    reader = get_reader(source)
    days = [local_time(timestamp(value)).date().isoformat() for value in dates]
    with reader.snapshot():
        scopes = market_scopes(reader, days)
        known = {s['selector']['trade_date'] for s in scopes
                 if s.get('format') == FORMAT and s.get('complete')}
        policy = getattr(source, 'pit_policy', 'research')
        if policy == 'strict' or not set(days) <= known:
            scopes = load_reference(reader, 'suspension', codes=codes, start=min(days), end=max(days))
        return suspension_event_details(scopes, codes, dates, policy=policy,
                                        next_open_dates=next_open_dates)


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
            listed,delisted=record.get('list_date'),record.get('delist_date')
            if not listed:
                if record.get('list_status') in {'G','UN'}:result.at[at,code]=-1
                continue
            if record.get('list_status')=='D' and not delisted:continue
            if day<listed or delisted and day>=delisted:
                result.at[at,code]=-1;continue
            if not calendar.get('complete') or len(calendar.get('rows',[]))!=1 or calendar['rows'][0].get('is_open')!=1:continue
            if policy=='strict' and not proven(calendar['rows'][0],timestamp(at)):continue
            if not evidence.get('event_query_complete') or any(r.get('suspend_type') not in {'S','R'} for r in scope['rows']):continue
            result.at[at,code]=0 if any(r.get('suspend_type')=='S' for r in scope['rows']) else 1
    result.attrs.update(suspension_lifecycle=life,granularity='day',pit_policy=policy,
                        suspension_policy='any_suspension',reference_versions=sorted({(s['revision_id'],s['_manifest_hash']) for s in scopes}))
    return result
