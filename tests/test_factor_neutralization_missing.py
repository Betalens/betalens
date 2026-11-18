import numpy as np
import pandas as pd
import pytest

from betalens.factor.preprocessing import neutralize_factor


@pytest.mark.parametrize('one_industry', [False, True])
def test_missing_industry_is_excluded_instead_of_becoming_base_industry(one_industry):
    factor = pd.Series([1., 2., 3., 10., 11., 12., 1000.], index=list('abcdefx'))
    labels = pd.Series(['A'] * 3 + (['A'] * 3 if one_industry else ['B'] * 3) + [None], index=factor.index)
    residual, stats = neutralize_factor(factor, industry_labels=labels, return_stats=True)
    assert not stats['skipped']
    assert stats['n_obs'] == 6
    assert np.isnan(residual['x'])
    assert np.allclose(residual.groupby(labels).mean(), 0., atol=1e-12)
