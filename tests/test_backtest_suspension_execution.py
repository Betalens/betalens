import numpy as np
import pandas as pd
import pytest
from betalens.backtest import BacktestBase, BacktestDataError
from betalens.backtest import backtest as module
from test_backtest import bars


@pytest.fixture
def execute(monkeypatch):
    def run(panel, weights, suspended=(), retired=None, unknown=(), **options):
        class Feed:
            pit_policy='research'
            def __init__(self,*a,**k):pass
            def close(self):pass
            def query_backtest_bars(self,codes,start,end,metrics):return panel.copy()
            def query_backtest_calendar(self,start,end):return pd.bdate_range(start,end)
            def query_trade_status_matrix(self,codes,dates,granularity=None):
                result=pd.DataFrame(1,index=pd.DatetimeIndex(dates),columns=codes,dtype='Int8')
                for day in suspended:result.loc[pd.Timestamp(day),:]=0
                for day in unknown:result.loc[pd.Timestamp(day),:]=pd.NA
                if retired:
                    result.loc[result.index>=pd.Timestamp(retired),:]=-1
                    result.attrs['suspension_lifecycle']={c:{'list_date':'1990-01-01','delist_date':retired} for c in codes}
                return result
        monkeypatch.setattr(module,'Datafeed',Feed)
        return BacktestBase(weights,'execution',100_000,verbose=False,end_date=panel.trade_date.max().date(),**options)
    return run


def test_halted_sell_waits_for_actual_resumption_and_gap_price(execute):
    panel=bars({'A':[100,np.nan,np.nan,80]})
    weights=pd.DataFrame({'A':[1.,0.]},index=pd.to_datetime(['2024-01-02','2024-01-03']))
    bt=execute(panel,weights,suspended=['2024-01-03','2024-01-04'])
    assert bt.rebalance_log.datetime.tolist()==list(pd.to_datetime(['2024-01-02 15:00','2024-01-05 15:00']))
    assert bt.rebalance_log.price.tolist()==[100,80]
    assert bt.position.A.tolist()==[1000,1000,1000,0]
    assert bt.daily_position_value.cash.tolist()==[0,0,0,80000]
    assert set(bt.execution_blocks.reason)=={'suspended'}
    assert bt.valuation_audit.stale.sum()==2


def test_halt_with_a_quote_still_cannot_fill(execute):
    panel=bars({'A':[100,90,80]})
    weights=pd.DataFrame({'A':[1.]},index=pd.to_datetime(['2024-01-02']))
    bt=execute(panel,weights,suspended=['2024-01-02','2024-01-03'])
    assert bt.rebalance_log.datetime.tolist()==[pd.Timestamp('2024-01-04 15:00')]
    assert bt.rebalance_log.iloc[0].price==80


def test_status_gap_on_non_rebalance_day_aborts(execute):
    panel=bars({'A':[100,90,80]})
    weights=pd.DataFrame({'A':[1.]},index=pd.to_datetime(['2024-01-02']))
    with pytest.raises(BacktestDataError,match='覆盖缺口'):
        execute(panel,weights,unknown=['2024-01-03'])


def test_unknown_status_after_exit_does_not_block_flat_account(execute):
    panel=bars({'A':[100,90,np.nan,np.nan]})
    weights=pd.DataFrame({'A':[1.,0.]},index=pd.to_datetime(['2024-01-02','2024-01-03']))
    bt=execute(panel,weights,unknown=['2024-01-04','2024-01-05'])
    assert bt.position.A.iloc[-1] == 0
    assert bt.market_data_gaps.reason.tolist() == ['unknown_day_missing_quote'] * 2


def test_unknown_status_without_quote_blocks_held_security(execute):
    panel=bars({'A':[100,np.nan,90]})
    weights=pd.DataFrame({'A':[1.]},index=pd.to_datetime(['2024-01-02']))
    with pytest.raises(BacktestDataError,match=r'缺少有效行情.*A.*2024-01-03'):
        execute(panel,weights,unknown=['2024-01-03'])


def test_delisting_exit_is_final_normal_close_and_prevents_reentry(execute,tmp_path):
    panel=bars({'A':[100,90,80,np.nan,70]})
    weights=pd.DataFrame({'A':[1.,1.,1.]},index=pd.to_datetime(['2024-01-02','2024-01-04','2024-01-08']))
    bt=execute(panel,weights,suspended=['2024-01-03'],retired='2024-01-05',ptc=.001)
    assert bt.rebalance_log.source.tolist()==['strategy','delist']
    assert bt.rebalance_log.iloc[-1].datetime==pd.Timestamp('2024-01-04 15:00')
    assert bt.position.A.iloc[-1]==0
    assert bt.delist_events.iloc[0].uses_hindsight
    assert bt.execution_policy['uses_hindsight']
    assert bt.valuation_adjustments.empty
    from betalens.analyst import Analyst
    import json
    exported=tmp_path/'delist.xlsx';bt.dump_to_excel(exported)
    assert Analyst.from_backtest(bt).an.metadata['execution_policy']['uses_hindsight']
    recovered=Analyst.from_excel(exported)
    assert json.loads(recovered.an.metadata['execution_policy'])['uses_hindsight']


def test_explicitly_disabled_checks_are_labelled(execute):
    panel=bars({'A':[100,90,80]})
    weights=pd.DataFrame({'A':[1.]},index=pd.to_datetime(['2024-01-02']))
    bt=execute(panel,weights,suspended=['2024-01-02'],check_trade_status=False)
    assert bt.rebalance_log.price.tolist()==[100]
    assert not bt.execution_policy['status_checks_enabled']
    assert bt.execution_policy['suspension']=='disabled'


def test_retirement_after_horizon_does_not_force_early_exit(execute):
    panel=bars({'A':[100,90,80]})
    weights=pd.DataFrame({'A':[1.]},index=pd.to_datetime(['2024-01-02']))
    bt=execute(panel,weights,retired='2024-01-05')
    assert bt.delist_events.empty and bt.position.A.iloc[-1]>0


def test_unfilled_retired_position_is_written_down_without_a_sale(execute,monkeypatch):
    from betalens.backtest import tradability
    original=tradability.prepare
    def unavailable_final_execution(*args):
        original(*args)
        args[0]._delist_times.clear()  # An unavailable final execution window.
    monkeypatch.setattr(tradability,'prepare',unavailable_final_execution)
    panel=bars({'A':[100,np.nan,np.nan,np.nan]})
    weights=pd.DataFrame({'A':[1.]},index=pd.to_datetime(['2024-01-02']))
    bt=execute(panel,weights,suspended=['2024-01-03','2024-01-04'],retired='2024-01-05')
    assert len(bt.rebalance_log)==1
    assert bt.nav.iloc[-1]==0
    assert bt.daily_position_value.cash.iloc[-1]==0
    assert bt.valuation_adjustments.iloc[0].cash_change==0
    assert bt.valuation_adjustments.iloc[0].pnl==-100000


def test_stop_order_waits_through_halt(execute):
    panel=bars({'A':[100,90,80,70,60]})
    weights=pd.DataFrame({'A':[1.]},index=pd.to_datetime(['2024-01-02']))
    bt=execute(panel,weights,suspended=['2024-01-04','2024-01-05'],risk={'stop_loss':.08,'execution_metric':'close'})
    assert bt.rebalance_log.iloc[-1].datetime==pd.Timestamp('2024-01-08 15:00')
    assert bt.rebalance_log.iloc[-1].price==60


def test_quote_without_volume_cannot_execute(execute):
    panel=bars({'A':[100,90,80]});panel['volume']=[0,0,1000]
    weights=pd.DataFrame({'A':[1.]},index=pd.to_datetime(['2024-01-02']))
    bt=execute(panel,weights)
    assert bt.rebalance_log.price.tolist()==[80]
    assert set(bt.execution_blocks.reason)=={'no_volume'}


def test_normal_day_missing_quote_is_a_data_gap(execute):
    panel=bars({'A':[100,np.nan,80]})
    weights=pd.DataFrame({'A':[1.]},index=pd.to_datetime(['2024-01-02']))
    with pytest.raises(BacktestDataError,match='缺少有效行情'):execute(panel,weights)


def test_missing_quotes_after_exit_remain_audited_without_blocking_flat_account(execute):
    panel=bars({'A':[100,90,np.nan,np.nan]})
    panel['volume']=[1000,1000,np.nan,np.nan]
    weights=pd.DataFrame({'A':[1.,0.,0.]},index=pd.to_datetime(['2024-01-02','2024-01-03','2024-01-04']))
    bt=execute(panel,weights)
    assert len(bt.market_data_gaps)==2
    assert bt.position.A.iloc[-1]==0
    assert bt.execution_policy['quote_gap_policy']=='raise_when_exposed'


def test_missing_quote_with_pending_entry_still_aborts(execute):
    panel=bars({'A':[100,np.nan,80]})
    weights=pd.DataFrame({'A':[0.,1.]},index=pd.to_datetime(['2024-01-02','2024-01-03']))
    with pytest.raises(BacktestDataError,match='缺少有效行情'):
        execute(panel,weights)
