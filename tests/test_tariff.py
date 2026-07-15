import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from actuaflow.exceptions import MissingColumnError
from actuaflow.tariff import FactorTable, TariffPlan
from actuaflow.tariff.rating_engine import build_tariff_from_glm


class DummyGLM:
    def __init__(self) -> None:
        self.coefficients_ = {
            "Intercept": 4.605170186,
            "age_group[T.26-35]": 0.0,
            "age_group[T.36+]": -0.223143551,
            "vehicle_type[T.suv]": 0.182321556,
        }


def test_factor_table_apply_and_to_df():
    table = FactorTable("age_group", {"18-25": 1.5, "26-35": 1.0, "36+": 0.8}, base_level="26-35")
    data = pd.Series(["18-25", "26-35", "unknown"])
    result = table.apply(data)

    assert result.tolist() == [1.5, 1.0, 1.0]
    df = table.to_df()
    assert set(df["age_group"]) == {"18-25", "26-35", "36+"}
    assert df.loc[df["age_group"] == "36+", "relativity"].iloc[0] == 0.8


def test_tariff_plan_add_tables_and_rate():
    plan = TariffPlan("PersonalAuto", "v1", base_rate=100.0, effective_date="2026-07-15", line_of_business="Auto")
    plan.add_factor_table(FactorTable("age_group", {"18-25": 1.5, "26-35": 1.0}))
    plan.add_factor_table(FactorTable("vehicle_type", {"sedan": 1.0, "suv": 1.2}))

    data = pd.DataFrame(
        [
            {"policy_id": "P001", "age_group": "18-25", "vehicle_type": "sedan", "exposure": 1.0},
            {"policy_id": "P002", "age_group": "26-35", "vehicle_type": "suv", "exposure": 2.0},
        ]
    )
    rated = plan.rate(data)

    assert rated.loc[0, "rate"] == 150.0
    assert rated.loc[1, "rate"] == 120.0
    assert rated.loc[1, "premium"] == 240.0


def test_tariff_plan_rate_with_trace_contains_each_factor():
    plan = TariffPlan("PersonalAuto", "v1", base_rate=100.0, effective_date="2026-07-15", line_of_business="Auto")
    plan.add_factor_table(FactorTable("age_group", {"18-25": 1.5, "26-35": 1.0}))
    plan.add_tier_rule("vehicle_type", {"sedan": 1.0, "suv": 1.1})

    data = pd.DataFrame(
        [{"policy_id": "P001", "age_group": "18-25", "vehicle_type": "suv", "exposure": 1.0}]
    )
    trace = plan.rate_with_trace(data)

    assert "rel_age_group" in trace.columns
    assert "tier_vehicle_type" in trace.columns
    assert trace.loc[0, "rate"] == 165.0


def test_tariff_plan_tier_and_eligibility_rules():
    plan = TariffPlan("PersonalAuto", "v1", base_rate=100.0, effective_date="2026-07-15", line_of_business="Auto")
    plan.add_factor_table(FactorTable("age_group", {"18-25": 1.2, "26-35": 1.0}))
    plan.add_tier_rule("vehicle_type", {"sedan": 1.0, "suv": 0.8})
    plan.add_eligibility_rule(lambda df: df["vehicle_type"] != "suv", "Exclude SUV")

    data = pd.DataFrame(
        [
            {"policy_id": "P001", "age_group": "18-25", "vehicle_type": "sedan", "exposure": 1.0},
            {"policy_id": "P002", "age_group": "26-35", "vehicle_type": "suv", "exposure": 1.0},
        ]
    )
    rated = plan.rate(data)

    assert rated.loc[0, "rate"] == 120.0
    assert bool(rated.loc[0, "eligible"]) is True
    assert bool(rated.loc[1, "eligible"]) is False
    assert rated.loc[1, "premium"] == 0.0


def test_tariff_plan_export_load_json_and_yaml(tmp_path):
    plan = TariffPlan("PersonalAuto", "v1", base_rate=100.0, effective_date="2026-07-15", line_of_business="Auto")
    plan.add_factor_table(FactorTable("age_group", {"18-25": 1.5, "26-35": 1.0}))

    json_path = tmp_path / "plan.json"
    yaml_path = tmp_path / "plan.yaml"

    plan.export_json(str(json_path))
    loaded_json = TariffPlan.load(str(json_path))
    assert loaded_json.base_rate == plan.base_rate
    assert loaded_json.name == plan.name

    plan.export_yaml(str(yaml_path))
    loaded_yaml = TariffPlan.load(str(yaml_path))
    assert loaded_yaml.base_rate == plan.base_rate
    assert loaded_yaml.name == plan.name


def test_tariff_plan_compare_versions_returns_dataframe():
    left = TariffPlan("PersonalAuto", "v1", base_rate=100.0, effective_date="2026-07-15", line_of_business="Auto")
    left.add_factor_table(FactorTable("age_group", {"18-25": 1.0, "26-35": 0.9}))
    right = TariffPlan("PersonalAuto", "v2", base_rate=110.0, effective_date="2026-08-01", line_of_business="Auto")
    right.add_factor_table(FactorTable("age_group", {"18-25": 1.0, "26-35": 0.95}))

    comparison = left.compare_versions(right)
    assert isinstance(comparison, pd.DataFrame)
    assert comparison.loc[comparison["field"] == "base_rate", "difference"].iloc[0] == 10.0
    factor_row = comparison.loc[(comparison["field"] == "factor:age_group") & (comparison["level"] == "26-35")].iloc[0]
    assert float(factor_row["right"]) == 0.95


def test_build_tariff_from_glm_creates_plan_with_relativities():
    plan = build_tariff_from_glm(
        DummyGLM(),
        base_level_map={"age_group": "18-25", "vehicle_type": "sedan"},
        name="PersonalAuto",
        version="v1",
    )

    assert plan.base_rate == pytest.approx(100.0, rel=1e-6)
    assert plan.factor_tables[0].factors["18-25"] == 1.0
    assert plan.factor_tables[0].factors["26-35"] == pytest.approx(1.0)
    assert plan.factor_tables[1].factors["suv"] == pytest.approx(np.exp(0.182321556))


def test_tariff_plan_missing_factor_column_raises():
    plan = TariffPlan("PersonalAuto", "v1", base_rate=100.0, effective_date="2026-07-15", line_of_business="Auto")
    plan.add_factor_table(FactorTable("age_group", {"18-25": 1.5}))
    data = pd.DataFrame([{"policy_id": "P001", "vehicle_type": "sedan", "exposure": 1.0}])

    with pytest.raises(MissingColumnError):
        plan.rate(data)
