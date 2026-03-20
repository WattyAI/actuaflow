import pandas as pd

from actuaflow.credibility.buhlmann import BuhlmannCredibility
from actuaflow.credibility.limited_fluctuation import LimitedFluctuationCredibility


def test_buhlmann_fit_credibility_blend_summary():
    data = pd.DataFrame({
        'group': ['A', 'A', 'B', 'B', 'C', 'C'],
        'exposure': [100, 110, 80, 90, 50, 60],
        'loss': [105, 110, 90, 95, 80, 75]
    })

    model = BuhlmannCredibility().fit(data, group_col='group', exposure_col='exposure', loss_col='loss')
    assert model.K >= 0
    z = model.credibility(100)
    assert 0 <= z <= 1

    blended = model.blend(experience_rate=1.1, exposure=100)
    assert blended >= 0

    summary = model.summary()
    assert 'K' in summary.columns


def test_buhlmann_summary_no_nans():
    data = pd.DataFrame({
        'group': ['A', 'A', 'B', 'B', 'C', 'C'],
        'exposure': [100, 110, 80, 90, 50, 60],
        'loss': [105, 110, 90, 95, 80, 75]
    })

    model = BuhlmannCredibility().fit(data, group_col='group', exposure_col='exposure', loss_col='loss')
    summary = model.summary()

    assert summary[['K', 'EPV', 'VHM', 'grand_mean', 'mean_exposure']].notna().all().all()
    assert summary[['group', 'exposure', 'group_mean', 'credibility', 'blended']].notna().all().all()


def test_limited_fluctuation():
    n_star = LimitedFluctuationCredibility.full_credibility_standard(cv_severity=0.5, p=0.95, r=0.1)
    assert n_star > 0

    z = LimitedFluctuationCredibility.credibility(n_claims=50, cv_severity=0.5, p=0.95, r=0.1)
    assert 0 <= z <= 1
