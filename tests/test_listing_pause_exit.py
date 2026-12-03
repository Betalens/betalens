"""Official listing-pause exits must wait for an observable executable opening."""
import numpy as np
import pandas as pd
from betalens.backtest import BacktestBase
from betalens.backtest import backtest as module
from betalens.factor.group_accounting import calculate_groups, ResearchExecutionContext
from test_backtest import bars


def event(known='2024-01-03T00:00:00+08:00'):
    return dict(code='A',event_type='listing_paused',effective_from='2024-01-03',
                research_available_from=known,document_sha256='a'*64,
                announcement_date='2024-01-02',source_url='https://static.cninfo.com.cn/finalpage/test.PDF')


def inputs():
    days=pd.bdate_range('2024-01-02',periods=5)
    panel=bars({'A':[100,np.nan,np.nan,80,90]},opens={'A':[100,np.nan,np.nan,60,70]})
    panel['volume']=[1000,np.nan,np.nan,1000,1000]
    status=pd.DataFrame({'A':pd.array([1,0,0,1,1],dtype='Int8')},index=days)
    status.attrs['listing_pause_events']=[event()]
    return days,panel,status


def run_main(monkeypatch,panel,status,weights,**kw):
    class Feed:
        pit_policy='research'
        def __init__(self,*a,**k):pass
        def close(self):pass
        def query_backtest_bars(self,*a,**k):return panel.copy()
        def query_backtest_calendar(self,start,end):return pd.bdate_range(start,end)
        def query_trade_status_matrix(self,codes,dates,**kw):return status.reindex(index=dates,columns=codes)
    monkeypatch.setattr(module,'Datafeed',Feed)
    return BacktestBase(weights,'pause',100_000,end_date=panel.trade_date.max().date(),verbose=False,**kw)


def test_main_exits_at_first_real_open_and_new_targets_cannot_cancel(monkeypatch):
    days,panel,status=inputs()
    weights=pd.DataFrame({'A':[1.,1.,1.]},index=days[[0,2,4]]+pd.Timedelta(hours=9,minutes=30))
    bt=run_main(monkeypatch,panel,status,weights,metric='close')
    sold=bt.rebalance_log[bt.rebalance_log.direction.eq('sell')]
    assert sold.source.tolist()==['listing_pause']
    assert sold.datetime.tolist()==[days[3]+pd.Timedelta(hours=9,minutes=30)]
    assert sold.price.tolist()==[60]
    assert bt.daily_position_value.cash.iloc[2]==0
    assert bt.daily_position_value.cash.iloc[3]==60_000
    assert bt.position.A.iloc[-1]==0
    assert bt.rebalance_log.direction.tolist()==['buy','sell']
    assert bt.execution_policy['listing_pause_exit']=='next_tradable_open'
    from betalens.experiments.snapshot import capture_backtest
    snapshot=capture_backtest(bt)
    pd.testing.assert_frame_equal(snapshot.tables['listing_pause_events'],bt.listing_pause_events)
    assert snapshot.metadata['calculation_version']==bt.calculation_version


def test_later_announcement_cannot_create_an_earlier_exit(monkeypatch):
    days,panel,status=inputs()
    status[:]=1
    panel=bars({'A':[100,110,120,130,140]});panel['volume']=1000
    status.attrs['listing_pause_events']=[event('2024-01-05T00:00:00+08:00')]
    weights=pd.DataFrame({'A':[1.]},index=[days[0]+pd.Timedelta(hours=9,minutes=30)])
    bt=run_main(monkeypatch,panel,status,weights,metric='open')
    assert bt.rebalance_log.iloc[-1].datetime==days[3]+pd.Timedelta(hours=9,minutes=30)
    assert (bt.position.A.iloc[:3]>0).all()


def test_group_forced_exit_uses_open_even_when_group_metric_is_close():
    days,panel,status=inputs()
    close=panel.pivot(index='trade_date',columns='code',values='close')
    opening=panel.pivot(index='trade_date',columns='code',values='open')
    volume=panel.pivot(index='trade_date',columns='code',values='volume')
    schedule=pd.DataFrame({'signal_date':days[[0,2,4]],'target_ts':days[[0,2,4]]+pd.Timedelta(hours=9,minutes=30),'valid':True})
    factors=pd.DataFrame({'signal_date':days[[0,2,4]],'code':['A']*3,'group':[1]*3})
    context=ResearchExecutionContext(status=status,volume=volume,open_prices=opening)
    nav,_=calculate_groups(close,close,factors,schedule,1,metric='close',execution_context=context)
    trades=context.audit['executions'];sold=trades[trades.side.eq('sell')]
    assert sold.reason.tolist()==['listing_pause_exit']
    assert sold.datetime.tolist()==[days[3]+pd.Timedelta(hours=9,minutes=30)]
    assert sold.price.tolist()==[60]
    assert context.audit['accounting'].iloc[2].cash==0
    assert context.audit['accounting'].iloc[3].cash==.6
    np.testing.assert_allclose(nav.G1,[1,1,1,.6,.6])


def test_future_pause_cannot_rewrite_group_prefix():
    days,panel,status=inputs()
    close=panel.pivot(index='trade_date',columns='code',values='close')
    opening=panel.pivot(index='trade_date',columns='code',values='open')
    volume=panel.pivot(index='trade_date',columns='code',values='volume')
    schedule=pd.DataFrame({'signal_date':[days[0]],'target_ts':[days[0]+pd.Timedelta(hours=9,minutes=30)],'valid':[True]})
    factors=pd.DataFrame({'signal_date':[days[0]],'code':['A'],'group':[1]})
    ctx=ResearchExecutionContext(status=status,volume=volume,open_prices=opening)
    full,_=calculate_groups(close,opening,factors,schedule,1,metric='open',execution_context=ctx)
    truncated=ResearchExecutionContext(status=status.iloc[:3],volume=volume.iloc[:3],open_prices=opening.iloc[:3])
    prefix,_=calculate_groups(close.iloc[:3],opening.iloc[:3],factors,schedule,1,metric='open',execution_context=truncated)
    pd.testing.assert_frame_equal(full.iloc[:3],prefix,check_freq=False)


def test_group_listing_exit_waits_for_open_when_only_close_is_observed():
    days,panel,status=inputs()
    close=panel.pivot(index='trade_date',columns='code',values='close')
    opening=panel.pivot(index='trade_date',columns='code',values='open')
    opening.iloc[3,0]=np.nan
    volume=panel.pivot(index='trade_date',columns='code',values='volume')
    schedule=pd.DataFrame({'signal_date':[days[0]],'target_ts':[days[0]+pd.Timedelta(hours=9,minutes=30)],'valid':[True]})
    factors=pd.DataFrame({'signal_date':[days[0]],'code':['A'],'group':[1]})
    context=ResearchExecutionContext(status=status,volume=volume,open_prices=opening)
    calculate_groups(close,close,factors,schedule,1,metric='close',execution_context=context)
    sold=context.audit['executions'].query("side == 'sell'")
    assert sold.reason.tolist()==['listing_pause_exit']
    assert sold.datetime.tolist()==[days[4]+pd.Timedelta(hours=9,minutes=30)]
    assert sold.price.tolist()==[70]
    assert context.audit['accounting'].iloc[3].cash==0
