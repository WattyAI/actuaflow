"""
Rating engine for tariff plan construction and scoring.

Provides utilities for building a tariff plan from a GLM model and for rating
datasets with traceable tariff output.

Author: Michael Watson
License: MPL-2.0
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, Optional

import pandas as pd

from actuaflow.exceptions import InvalidValueError
from actuaflow.tariff.factor_table import FactorTable
from actuaflow.tariff.tariff_plan import TariffPlan


def build_tariff_from_glm(
    model: Any,
    base_level_map: Dict[str, Any],
    name: str,
    version: str,
    effective_date: Optional[str] = None,
    line_of_business: str = "",
) -> TariffPlan:
    """
    Build a tariff plan from a fitted GLM-like model.

    Parameters
    ----------
    model : Any
        Model object exposing a coefficients_ dictionary.
    base_level_map : dict
        Mapping of factor variables to base levels.
    name : str
        Tariff plan name.
    version : str
        Tariff plan version.
    effective_date : str, optional
        Effective date for the tariff plan.
    line_of_business : str
        Line of business code or description.

    Returns
    -------
    TariffPlan
        Generated tariff plan using model coefficients.
    """
    coefficients = getattr(model, "coefficients_", None)
    if coefficients is None or not isinstance(coefficients, dict):
        raise InvalidValueError(
            column="model",
            constraint="Model must expose coefficients_ as a dict",
        )

    intercept = coefficients.get("Intercept") if "Intercept" in coefficients else coefficients.get("const")
    if intercept is None:
        raise InvalidValueError(
            column="intercept",
            constraint="Model coefficients must contain an intercept",
        )

    plan = TariffPlan(
        name=name,
        version=version,
        base_rate=float(pd.np.exp(intercept)) if hasattr(pd, "np") else float(__import__("numpy").exp(intercept)),
        effective_date=effective_date or date.today().isoformat(),
        line_of_business=line_of_business,
    )

    for variable, base_level in base_level_map.items():
        if not isinstance(variable, str):
            raise InvalidValueError(
                column="base_level_map",
                constraint="Factor names must be strings",
            )
        relativity_map: Dict[str, float] = {str(base_level): 1.0}
        pattern = re.compile(rf"^{re.escape(variable)}\[T\.(?P<level>.+?)\]$")
        for key, value in coefficients.items():
            match = pattern.match(str(key))
            if not match:
                continue
            relativity_map[match.group("level")] = float(__import__("numpy").exp(value))
        plan.add_factor_table(FactorTable(variable=variable, factors=relativity_map, base_level=base_level))

    return plan


class RatingEngine:
    """
    Rating engine wrapper for TariffPlan.

    Parameters
    ----------
    tariff_plan : TariffPlan
        Tariff plan instance used for rating.
    """

    def __init__(self, tariff_plan: TariffPlan) -> None:
        self.tariff_plan = tariff_plan

    def rate(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Rate a dataset using the contained tariff plan.

        Parameters
        ----------
        data : pd.DataFrame
            Input rating dataset.

        Returns
        -------
        pd.DataFrame
            Rated dataset with premium values.
        """
        return self.tariff_plan.rate(data)

    def rate_with_trace(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Rate a dataset and return trace-level output.

        Parameters
        ----------
        data : pd.DataFrame
            Input rating dataset.

        Returns
        -------
        pd.DataFrame
            Rated dataset with tariff trace columns.
        """
        return self.tariff_plan.rate_with_trace(data)
