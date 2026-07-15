"""
Tariff plan implementation for ActuaFlow.

Supports base rates, factor table application, tier adjustments, eligibility
rules, serialization, and version comparison.

Author: Michael Watson
License: MPL-2.0
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import yaml

from actuaflow.exceptions import InvalidValueError, MissingColumnError
from actuaflow.tariff.factor_table import FactorTable


RuleFn = Callable[[Union[pd.DataFrame, pd.Series]], Union[pd.Series, bool]]


class TariffPlan:
    """
    Tariff plan object for rating.

    Parameters
    ----------
    name : str
        Tariff plan name.
    version : str
        Version label.
    base_rate : float
        Base rate before factor relativities.
    effective_date : str
        Effective date for the tariff plan.
    line_of_business : str
        Line of business identifier.

    Attributes
    ----------
    factor_tables : list[FactorTable]
        Tables containing factor relativities.
    tier_rules : list[dict]
        Tier adjustment definitions.
    eligibility_rules : list[dict]
        Eligibility functions and descriptions.
    """

    def __init__(
        self,
        name: str,
        version: str,
        base_rate: float,
        effective_date: str,
        line_of_business: str,
    ) -> None:
        if not name or not isinstance(name, str):
            raise InvalidValueError(
                column="name",
                constraint="TariffPlan name must be a non-empty string",
            )
        if not version or not isinstance(version, str):
            raise InvalidValueError(
                column="version",
                constraint="TariffPlan version must be a non-empty string",
            )
        self.name = name
        self.version = version
        self.base_rate = float(base_rate)
        self.effective_date = effective_date
        self.line_of_business = line_of_business
        self.factor_tables: List[FactorTable] = []
        self.eligibility_rules: List[Dict[str, Any]] = []
        self.tier_rules: List[Dict[str, Any]] = []

    def add_factor_table(self, table: FactorTable) -> None:
        """
        Add a factor table to the tariff plan.

        Parameters
        ----------
        table : FactorTable
            FactorTable instance containing level relativities.
        """
        if not isinstance(table, FactorTable):
            raise InvalidValueError(
                column="table",
                constraint="factor_table must be a FactorTable instance",
            )
        self.factor_tables.append(table)

    def add_eligibility_rule(self, rule_fn: RuleFn, description: str) -> None:
        """
        Add an eligibility rule to the tariff plan.

        Parameters
        ----------
        rule_fn : callable
            Function that returns a boolean mask or value given input data.
        description : str
            Description of the eligibility rule.
        """
        if not callable(rule_fn):
            raise InvalidValueError(
                column="rule_fn",
                constraint="Eligibility rule must be callable",
            )
        self.eligibility_rules.append(
            {"fn": rule_fn, "description": description}
        )

    def add_tier_rule(self, tier_col: str, tier_map: Dict[Any, float]) -> None:
        """
        Add a tier adjustment rule.

        Parameters
        ----------
        tier_col : str
            Column name containing tier values.
        tier_map : dict
            Mapping of tier values to multiplicative adjustments.
        """
        if not tier_col or not isinstance(tier_col, str):
            raise InvalidValueError(
                column="tier_col",
                constraint="Tier column must be a non-empty string",
            )
        if not isinstance(tier_map, dict) or not tier_map:
            raise InvalidValueError(
                column="tier_map",
                constraint="Tier map must be a non-empty dictionary",
            )
        self.tier_rules.append(
            {
                "tier_col": tier_col,
                "tier_map": {str(level): float(value) for level, value in tier_map.items()},
            }
        )

    def rate(self, data: pd.DataFrame, exposure_col: str = "exposure") -> pd.DataFrame:
        """
        Rate input data using the tariff plan.

        Parameters
        ----------
        data : pd.DataFrame
            Input rating dataset.
        exposure_col : str
            Exposure column name used to calculate premium.

        Returns
        -------
        pd.DataFrame
            Rated table including rate, eligible, and premium.
        """
        return self._score(data, exposure_col=exposure_col, trace=False)

    def rate_with_trace(self, data: pd.DataFrame, exposure_col: str = "exposure") -> pd.DataFrame:
        """
        Rate input data and keep detailed trace columns.

        Parameters
        ----------
        data : pd.DataFrame
            Input rating dataset.
        exposure_col : str
            Exposure column name used to calculate premium.

        Returns
        -------
        pd.DataFrame
            Rated table including factor and tier-level trace columns.
        """
        return self._score(data, exposure_col=exposure_col, trace=True)

    def export_json(self, path: str) -> None:
        """
        Export the tariff plan to a JSON file.

        Parameters
        ----------
        path : str
            Output JSON file path.
        """
        Path(path).write_text(self.to_json())

    def export_yaml(self, path: str) -> None:
        """
        Export the tariff plan to a YAML file.

        Parameters
        ----------
        path : str
            Output YAML file path.
        """
        Path(path).write_text(self.to_yaml())

    @classmethod
    def load(cls, path: str) -> "TariffPlan":
        """
        Load a tariff plan from JSON or YAML.

        Parameters
        ----------
        path : str
            JSON or YAML file path.

        Returns
        -------
        TariffPlan
            Loaded tariff plan instance.
        """
        payload = Path(path)
        if not payload.exists():
            raise FileNotFoundError(f"TariffPlan file not found: {path}")
        text = payload.read_text()
        suffix = payload.suffix.lower()
        if suffix == ".json":
            return cls.from_json(text)
        if suffix in {".yml", ".yaml"}:
            return cls.from_yaml(text)
        try:
            return cls.from_json(text)
        except Exception:
            return cls.from_yaml(text)

    def compare_versions(self, other: "TariffPlan") -> pd.DataFrame:
        """
        Compare two tariff plans and summarize differences.

        Parameters
        ----------
        other : TariffPlan
            The other tariff plan to compare against.

        Returns
        -------
        pd.DataFrame
            Comparison table including left/right values and differences.
        """
        if not isinstance(other, TariffPlan):
            raise InvalidValueError(
                column="other",
                constraint="Comparison target must be a TariffPlan instance",
            )

        rows: List[Dict[str, Any]] = []
        rows.append(
            {
                "field": "base_rate",
                "left": self.base_rate,
                "right": other.base_rate,
                "difference": other.base_rate - self.base_rate,
            }
        )
        rows.append(
            {
                "field": "version",
                "left": self.version,
                "right": other.version,
                "difference": None,
            }
        )
        rows.append(
            {
                "field": "effective_date",
                "left": self.effective_date,
                "right": other.effective_date,
                "difference": None,
            }
        )
        for table in self.factor_tables + other.factor_tables:
            pass

        left_factors = {table.variable: table for table in self.factor_tables}
        right_factors = {table.variable: table for table in other.factor_tables}
        all_variables = sorted(set(left_factors) | set(right_factors))
        for variable in all_variables:
            left_levels = left_factors.get(variable).factors if variable in left_factors else {}
            right_levels = right_factors.get(variable).factors if variable in right_factors else {}
            all_levels = sorted(set(left_levels) | set(right_levels))
            for level in all_levels:
                rows.append(
                    {
                        "field": f"factor:{variable}",
                        "level": level,
                        "left": left_levels.get(level),
                        "right": right_levels.get(level),
                        "difference": (
                            None
                            if level not in left_levels or level not in right_levels
                            else right_levels[level] - left_levels[level]
                        ),
                    }
                )

        return pd.DataFrame(rows)

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize the tariff plan to a dictionary.

        Returns
        -------
        dict
            Dictionary representation of the tariff plan.
        """
        return {
            "name": self.name,
            "version": self.version,
            "base_rate": self.base_rate,
            "effective_date": self.effective_date,
            "line_of_business": self.line_of_business,
            "factor_tables": [table.to_dict() for table in self.factor_tables],
            "tier_rules": deepcopy(self.tier_rules),
            "eligibility_rules": [
                {"description": rule["description"]} for rule in self.eligibility_rules
            ],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "TariffPlan":
        """
        Deserialize a tariff plan from a dictionary.

        Parameters
        ----------
        payload : dict
            Dictionary representation of a tariff plan.

        Returns
        -------
        TariffPlan
            Deserialized tariff plan instance.
        """
        plan = cls(
            name=str(payload["name"]),
            version=str(payload["version"]),
            base_rate=float(payload["base_rate"]),
            effective_date=str(payload.get("effective_date", "")),
            line_of_business=str(payload.get("line_of_business", "")),
        )
        for table_payload in payload.get("factor_tables", []):
            plan.add_factor_table(
                FactorTable(
                    variable=str(table_payload["variable"]),
                    factors={
                        str(level): float(value)
                        for level, value in table_payload.get("factors", {}).items()
                    },
                )
            )
        plan.tier_rules = deepcopy(payload.get("tier_rules", []))
        plan.eligibility_rules = []
        return plan

    def to_json(self, indent: int = 2) -> str:
        """
        Convert the tariff plan to a JSON string.

        Parameters
        ----------
        indent : int
            JSON indentation level.

        Returns
        -------
        str
            JSON string representation.
        """
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, payload: str) -> "TariffPlan":
        """
        Load a tariff plan from JSON text.

        Parameters
        ----------
        payload : str
            JSON string representing a tariff plan.

        Returns
        -------
        TariffPlan
            Deserialized tariff plan.
        """
        return cls.from_dict(json.loads(payload))

    def to_yaml(self) -> str:
        """
        Convert the tariff plan to YAML.

        Returns
        -------
        str
            YAML string representation.
        """
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_yaml(cls, payload: str) -> "TariffPlan":
        """
        Load a tariff plan from YAML text.

        Parameters
        ----------
        payload : str
            YAML string representing a tariff plan.

        Returns
        -------
        TariffPlan
            Deserialized tariff plan.
        """
        return cls.from_dict(yaml.safe_load(payload))

    def _score(self, data: pd.DataFrame, exposure_col: str, trace: bool) -> pd.DataFrame:
        """
        Internal scoring helper.

        Parameters
        ----------
        data : pd.DataFrame
            Input rating dataset.
        exposure_col : str
            Exposure column name.
        trace : bool
            Whether to include trace columns.

        Returns
        -------
        pd.DataFrame
            Scored rating table.
        """
        if not isinstance(data, pd.DataFrame):
            raise InvalidValueError(
                column="data",
                constraint="Data must be a pandas DataFrame",
            )
        result = data.copy()
        result["base_rate"] = self.base_rate

        factor_columns = []
        for table in self.factor_tables:
            if table.variable not in result.columns:
                raise MissingColumnError(
                    column=table.variable,
                    available_columns=result.columns.tolist(),
                )
            rel_column = f"rel_{table.variable}"
            result[rel_column] = table.apply(result[table.variable])
            factor_columns.append(rel_column)

        tier_columns = []
        for tier in self.tier_rules:
            tier_col = tier["tier_col"]
            if tier_col not in result.columns:
                raise MissingColumnError(
                    column=tier_col,
                    available_columns=result.columns.tolist(),
                )
            tier_column = f"tier_{tier_col}"
            result[tier_column] = result[tier_col].astype(str).map(tier["tier_map"]).fillna(1.0).astype(float)
            tier_columns.append(tier_column)

        multiplier_columns = factor_columns + tier_columns
        if multiplier_columns:
            result["rate_multiplier"] = result[multiplier_columns].prod(axis=1)
        else:
            result["rate_multiplier"] = 1.0

        result["rate"] = result["base_rate"] * result["rate_multiplier"]
        result["eligible"] = self._compute_eligibility(result).astype(bool)

        if exposure_col in result.columns:
            result["premium"] = result["rate"] * result[exposure_col]
            result.loc[~result["eligible"], "premium"] = 0.0
        else:
            result["premium"] = np.nan

        if not trace:
            keep_cols = list(data.columns) + ["base_rate", "rate_multiplier", "rate", "eligible", "premium"]
            result = result[keep_cols]
        return result

    def _compute_eligibility(self, data: pd.DataFrame) -> pd.Series:
        """
        Evaluate eligibility rules against the data.

        Parameters
        ----------
        data : pd.DataFrame
            Rated data table.

        Returns
        -------
        pd.Series
            Boolean eligibility mask.
        """
        mask = pd.Series(True, index=data.index)
        for rule in self.eligibility_rules:
            result = rule["fn"](data)
            if isinstance(result, pd.Series):
                mask &= result.astype(bool)
            elif isinstance(result, bool):
                mask &= result
            else:
                mask &= data.apply(lambda row: bool(rule["fn"](row)), axis=1)
        return mask

    def __repr__(self) -> str:
        return (
            f"<TariffPlan name={self.name!r} version={self.version!r} "
            f"base_rate={self.base_rate} line_of_business={self.line_of_business!r}>"
        )
