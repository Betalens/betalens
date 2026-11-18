from datetime import date

import pytest

from betalens.datafeed.contracts import PITUnavailableError, VersionConflictError
from betalens.datafeed.industry import RESEARCH_VERSION_POLICY, query_industry
from test_datafeed_research import industry_reader


def managed_reader():
    reader = industry_reader()
    reader.types['industry_scheme_dim'].update(research_valid_from='date', research_valid_to='date',
                                               research_selection_basis='text')
    for row in reader.tables['industry_scheme_dim']:
        row.update(research_valid_from=date(2021, 12, 13) if row['scheme_code'] == 'SW2021' else date(2005, 1, 1),
                   research_valid_to=date(2021, 12, 13) if row['scheme_code'] == 'SW2014' else None,
                   research_selection_basis=RESEARCH_VERSION_POLICY)
    for row in reader.tables['security_industry_membership']:
        row.update(valid_from=date(2000, 1, 1), available_at='2000-01-02')
    return reader


def test_explicit_research_backcast_and_exact_source_version_cutover():
    reader = managed_reader()
    dates = ['2005-01-04', '2013-12-31', '2021-12-12', '2021-12-13', '2024-01-02']
    for level in [1, 2, 3]:
        result = query_industry(reader, ['A'], dates, level=level)
        assert [r['scheme_code'] for r in result.remark] == ['SW2014'] * 3 + ['SW2021'] * 2
        assert all(r['classification_selection_basis'] == RESEARCH_VERSION_POLICY for r in result.remark)
        assert result.remark.iloc[0]['classification_event_date'] == date(2014, 1, 1)
    assert query_industry(reader, ['A'], ['2005-01-04'], 'CITICS').ind_code.notna().all()
    with pytest.raises(PITUnavailableError):
        query_industry(reader, ['A'], ['2004-12-31'])
    with pytest.raises(PITUnavailableError):
        query_industry(reader, ['A'], ['2021-12-13'], 'SW2014')


def test_new_version_missing_labels_does_not_fall_back_to_retired_scheme():
    reader = managed_reader()
    reader.tables['security_industry_membership'] = [r for r in reader.tables['security_industry_membership']
                                                     if r['scheme_code'] != 'SW2021']
    result = query_industry(reader, ['A'], ['2024-01-02'])
    assert result.ind_code.isna().all()
    assert result.remark.iloc[0]['scheme_code'] == 'SW2021'


def test_research_override_never_weakens_strict_availability():
    with pytest.raises(PITUnavailableError):
        query_industry(managed_reader(), ['A'], ['2005-01-04'], pit_policy='strict')


@pytest.mark.parametrize('damage', ['overlap', 'unknown_policy', 'missing_start'])
def test_invalid_managed_version_metadata_fails_closed(damage):
    reader = managed_reader()
    row = reader.tables['industry_scheme_dim'][1]
    if damage == 'overlap':
        row['research_valid_from'] = date(2020, 1, 1)
    elif damage == 'unknown_policy':
        row['research_selection_basis'] = 'assume_everything'
    else:
        row['research_valid_from'] = None
    with pytest.raises(VersionConflictError):
        query_industry(reader, ['A'], ['2021-01-04'])
