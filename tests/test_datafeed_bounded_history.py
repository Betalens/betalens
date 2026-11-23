from datetime import date
import pandas as pd

from betalens.datafeed.daily import query_daily_market, year_ranges
from betalens.datafeed.contracts import timestamp
from datafeed_support import market_reader, quote


def test_year_windows_are_disjoint_and_include_leap_days_and_endpoints():
    assert list(year_ranges('2024-12-31', '2025-01-01')) == [
        (date(2024, 12, 31), date(2024, 12, 31)), (date(2025, 1, 1), date(2025, 1, 1))]
    assert list(year_ranges('2024-02-28', '2024-03-01')) == [(date(2024, 2, 28), date(2024, 3, 1))]


def test_bounded_history_preserves_observations_and_as_of():
    reader = market_reader([quote(at='2023-12-29 15:00'), quote(at='2024-01-02 15:00', value=20),
                            quote(at='2025-01-02 15:00', value=30)])
    full = query_daily_market(reader, 'market_daily_post_adjusted', ['A'], '2023-01-01', '2025-12-31', ['close'],
                              as_of='2024-12-31')
    pieces = [query_daily_market(reader, 'market_daily_post_adjusted', ['A'], f'{year}-01-01', f'{year}-12-31', ['close'],
                                as_of='2024-12-31') for year in [2023, 2024, 2025]]
    pd.testing.assert_frame_equal(full['close'], pd.concat([part['close'] for part in pieces if not part['close'].empty]))
    assert full['close']['A'].tolist() == [10, 20]
    assert len(full['close'].attrs['availability_upper']) == 2
