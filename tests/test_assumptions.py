import json
from pathlib import Path

import numpy as np
import pandas as pd

from actuaflow.assumptions.projection import AssumptionProjector, InflationAdjuster


def test_assumption_projector_basic_trend_and_apply_all(tmp_path: Path):
    data = pd.DataFrame({
        "year": [2020, 2021, 2022, 2023],
        "severity": [100.0, 120.0, 110.0, 130.0],
    })

    projector = AssumptionProjector(base_year=2020, target_year=2025)
    projector.add_trend("severity", 0.1, method="exponential", comment="10% inflation")

    projected = projector.project_column(data, col="severity", date_col="year")

    expected = data["severity"] * (1.1 ** (2025 - data["year"]))
    assert np.allclose(projected, expected)
    assert projected.name == "severity_projected"

    out = projector.apply_all(data, date_col="year", inplace=False)
    assert "severity_projected" in out.columns

    table = projector.assumption_table()
    assert table.loc[0, "variable"] == "severity"
    assert table.loc[0, "annual_rate"] == 0.1

    file_path = tmp_path / "assumptions.json"
    projector.save_assumptions(file_path)

    loaded = AssumptionProjector.load_assumptions(file_path)
    assert loaded.base_year == 2020
    assert loaded.target_year == 2025
    assert loaded.trends["severity"].annual_rate == 0.1


def test_inflation_adjuster_cpi_adjustment():
    data = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01", "2021-01-01", "2022-01-01"]),
        "loss": [100.0, 110.0, 120.0],
    })

    cpi = pd.Series([250.0, 260.0, 270.0], index=[2020, 2021, 2022])

    adj = InflationAdjuster(base_year=2020, target_year=2025)
    adjusted_loss = adj.adjust_for_cpi(data, loss_col="loss", cpi_series=cpi, date_col="date")

    expected = data["loss"].to_numpy() * (cpi.loc[data["date"].dt.year].to_numpy() / 250.0)
    assert np.allclose(adjusted_loss.to_numpy(), expected)

    adj.add_severity_inflation(0.03, comment="3% severity inflation")
    adj.add_frequency_trend(0.02, comment="2% frequency")

    table = adj.assumption_table()
    assert "severity" in table["variable"].values
    assert "frequency" in table["variable"].values
