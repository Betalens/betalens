"""Daily execution barriers and explicitly retrospective delisting exits."""
import numpy as np
import pandas as pd


def prepare(engine, feed_factory, error):
    engine.effective_target_weight=engine.weight.copy()
    engine.effective_target_weight['cash']=1.0-engine.effective_target_weight[engine.codes].sum(axis=1)
    engine.trade_status=None;engine.trade_status_matrix=None;engine._status_daily=None
    engine._execution_block_rows=[];engine._execution_block_keys=set()
    engine._delist_rows=[];engine._valuation_adjustments=[];engine._delist_times={};engine._delist_dates={}
    engine._delist_closed=set()
    engine._normal_quote_gaps={};engine._market_gap_rows=[]
    engine._execution_volumes=None
    engine._listing_pause_times={};engine._listing_pause_blocked=set();engine._listing_pause_rows=[]
    if not engine.check_trade_status or not engine.active_codes:return
    if 'volume' in engine.market_bars:
        engine._execution_volumes=engine.market_bars.pivot(index='trade_date',columns='code',values='volume')
    db=feed_factory(engine.trade_status_table)
    try:
        if hasattr(db,'query_trade_status_matrix'):
            status=db.query_trade_status_matrix(engine.active_codes,list(engine.trade_days),granularity='day')
        else:
            raw=db.query_trade_status({'codes':engine.active_codes,'dates':[str(v.date()) for v in engine.trade_days]})
            raw['datetime']=pd.to_datetime(raw['datetime']).dt.normalize()
            status=raw.pivot(index='datetime',columns='code',values='value')
        lifecycles=status.attrs.get('suspension_lifecycle',{})
        status.index=pd.DatetimeIndex(status.index).normalize()
        engine._status_daily=status.reindex(index=engine.trade_days,columns=engine.active_codes).astype('Int8')
        by_code=engine.market_bars.groupby('code',sort=False).indices
        days=engine._status_daily.index
        codes=engine._status_daily.columns
        quoted=np.zeros((len(days),len(codes)),dtype=bool)
        day_locs=days.get_indexer(engine.market_bars.trade_date)
        code_locs=codes.get_indexer(engine.market_bars.code)
        priced=(day_locs>=0)&(code_locs>=0)&engine.market_bars.close.notna().to_numpy()&engine.market_bars.raw_close.notna().to_numpy()
        quoted[day_locs[priced],code_locs[priced]]=True
        values=engine._status_daily.to_numpy(dtype=np.int8,na_value=-128)
        for column,code in enumerate(codes):
            for day in days[np.flatnonzero(np.isin(values[:,column],[1,-128])&~quoted[:,column])]:
                engine._normal_quote_gaps.setdefault(day,set()).add(code)
                reason='normal_day_missing_quote' if values[days.get_loc(day),column]==1 else 'unknown_day_missing_quote'
                engine._market_gap_rows.append({'datetime':day,'code':code,'reason':reason})
        # Preserve the old target-time presentation without allocating a long
        # table for every stock/day. Execution uses the full daily matrix.
        target=engine._status_daily.reindex(engine.weight.index.normalize())
        target.index=engine.weight.index;engine.trade_status_matrix=target
        engine.trade_status=target.rename_axis(index='datetime',columns='code').stack(future_stack=True).rename('value').reset_index()
        engine.trade_status.attrs.update(status.attrs)
        from .listing_pause import exit_triggers
        engine._listing_pause_times = exit_triggers(status.attrs.get('listing_pause_events', []),
            engine.active_codes, engine.trade_days, engine.start, engine.end, engine._clocks['open'])
        for code in engine.active_codes:
            life=lifecycles.get(code,{})
            if not life.get('delist_date'):continue
            retired=pd.Timestamp(life['delist_date']).normalize()
            if retired>engine.end.normalize():continue
            engine._delist_dates[code]=retired
            if getattr(db,'pit_policy','research')=='strict':
                raise error('last_tradable_close 使用事后退市信息，不能用于 strict 回测')
            panel=engine.market_bars.iloc[by_code.get(code,[])].copy()
            if panel.empty:continue
            good=panel.trade_date.lt(retired)&panel.close.notna()&panel.raw_close.notna()
            good &= engine._status_daily[code].reindex(panel.trade_date).eq(1).fillna(False).to_numpy()
            if 'volume' in panel:good &= panel.volume.fillna(0).gt(0)
            candidates=panel.loc[good,'trade_date']
            if len(candidates):
                exit_at=candidates.max()+engine._clocks['close']
                if engine.start<=exit_at<=engine.end:engine._delist_times[code]=exit_at
    except error:raise
    except Exception as exc:
        raise error('停牌状态查询失败，已中止回测: '+str(exc)) from exc
    finally:db.close()


def permitted(engine,code,at,order):
    if not engine.check_trade_status:return True
    if engine._values.get(code,0)==0 and order['target_weight']==0:
        return True  # A flat no-op cannot trade, even when there is no quote.
    day=at.normalize()
    value=engine._status_daily.at[day,code] if day in engine._status_daily.index else None
    reason=None
    if value is None:reason='not_open'
    elif pd.isna(value):
        require_known_status(engine,code,day)
    elif value==0:reason='suspended'
    elif value==-1:reason='not_listed'
    if code in engine._delist_closed or day>=engine._delist_dates.get(code,pd.Timestamp.max.normalize()):reason='delisted'
    if reason is None and engine._execution_volumes is not None:
        volumes=engine._execution_volumes
        volume=volumes.at[day,code] if day in volumes.index and code in volumes else None
        if volume is None or pd.isna(volume):
            from .backtest import BacktestDataError
            raise BacktestDataError('正常交易日缺少成交量，不能模拟成交: '+code+' '+str(day.date()))
        if volume<=0:reason='no_volume'
    if reason:
        key=(code,day,reason)
        if key not in engine._execution_block_keys:
            engine._execution_block_keys.add(key)
            engine._execution_block_rows.append({'datetime':at,'code':code,'order_id':order['order_id'],'reason':reason})
        return False
    return True


def require_known_status(engine,code,day):
    from .backtest import BacktestDataError

    if code in engine._normal_quote_gaps.get(day, ()):
        raise BacktestDataError('交易状态未确认或缺少有效行情，已中止回测: '+code+' '+str(day.date()))
    raise BacktestDataError('停牌覆盖缺口，已中止回测: '+code+' '+str(day.date()))


def delisting_events(engine,at):
    for code,exit_at in engine._delist_times.items():
        if at!=exit_at:continue
        engine._delist_closed.add(code)
        if code in engine._pending:engine._pending.pop(code)['status']='delist_cancelled'
        if abs(engine._values[code])>1e-7:
            order=engine._new_order(code,at,0.0,'close',source='delist')
            engine._pending[code]=order
        engine._delist_rows.append({'datetime':at,'code':code,'reason':'last_tradable_close',
                                   'delist_date':engine._delist_dates[code],'uses_hindsight':True})
    for code,retired in engine._delist_dates.items():
        if at!=retired+engine._clocks['close']:continue
        if code in engine._pending:engine._pending.pop(code)['status']='delisted_unfilled'
        before=engine._values[code]
        if abs(before)>1e-7:
            engine._values[code]=0.0;engine._pnl[code]-=before
            engine._valuation_adjustments.append({'datetime':at,'code':code,'reason':'delist_write_down_zero',
                                                  'value_before':before,'value_after':0.0,'pnl':-before,'cash_change':0.0})
        engine._delist_closed.add(code)


def finish(engine):
    engine.market_data_gaps=pd.DataFrame(engine._market_gap_rows,columns=['datetime','code','reason'])
    engine.execution_blocks=pd.DataFrame(engine._execution_block_rows,columns=['datetime','code','order_id','reason'])
    engine.delist_events=pd.DataFrame(engine._delist_rows,columns=['datetime','code','reason','delist_date','uses_hindsight'])
    engine.valuation_adjustments=pd.DataFrame(engine._valuation_adjustments,columns=['datetime','code','reason','value_before','value_after','pnl','cash_change'])
    engine.execution_policy={'status_checks_enabled':bool(engine.check_trade_status),
                             'suspension':'any_suspension' if engine.check_trade_status else 'disabled',
                             'unknown':'raise','delist_policy':'last_tradable_close',
                             'delist_untradable':'write_down_zero','uses_hindsight':bool(engine._delist_dates)}
    engine.execution_policy.update(quote_gap_policy='raise_when_exposed',
                                   unexposed_quote_gap_count=len(engine._market_gap_rows),
                                   noop_target_count=getattr(engine,'_noop_targets',0))
    engine.listing_pause_events=pd.DataFrame(engine._listing_pause_rows,
        columns=['datetime','code','reason','execution_policy'])
    engine.execution_policy.update(listing_pause_exit='next_tradable_open',
                                   listing_pause_reentry='blocked_after_known_pause')
    engine.nav.attrs.update(execution_policy=engine.execution_policy)
