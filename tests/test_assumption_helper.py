import pandas as pd
import numpy as np

from actuaflow.assumptions.assumption_helper import AssumptionHelper


def test_fit_trend_recommendation():
    data = pd.DataFrame({
        "year": [2018, 2019, 2020, 2021],
        "value": [100.0, 110.0, 121.0, 133.1],
    })

    result = AssumptionHelper.fit_trend(data, value_col="value", date_col="year")
    assert "ols_rate" in result
    assert "recommendation" in result
    assert result["recommendation"] in ["ols_rate", "wls_rate", "ets_rate", "rolling_3yr_rate"]


def test_sensitivity_table():
    df = AssumptionHelper.sensitivity_table(base_rate=0.05, n_years=3, range_pct=0.2)
    assert df.shape == (7, 4)
    assert np.isclose(df.iloc[3]["year_1"], (1 + 0.05) ** 1)


def test_suggest_credibility_weight():
    out = AssumptionHelper.suggest_credibility_weight(8, line_of_business="home")
    assert out["credibility_weight"] == 0.8


def test_volatility_test_stable():
    data = pd.DataFrame({
        "year": [2015, 2016, 2017, 2018, 2019, 2020],
        "value": [100, 102, 104, 105, 107, 108],
    })

    out = AssumptionHelper.volatility_test(data, value_col="value", date_col="year", n_windows=3)
    assert "cv" in out
    assert isinstance(out["stable"], bool)


def test_plot_trend_fit_returns_figure():
    data = pd.DataFrame({
        "year": [2015, 2016, 2017, 2018, 2019],
        "value": [100, 108, 120, 135, 150],
    })

    fig = AssumptionHelper.plot_trend_fit(data, value_col="value", date_col="year")
    assert hasattr(fig, "savefig")
