"""
Projection Module

Defines classes for building and applying assumption projection trends.

Provides:
- AssumptionTrend data objects
- AssumptionProjector for multi-variable forecast
- Serialization helpers (JSON)

Author: Michael Watson
License: MPL-2.0
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd


@dataclass
class AssumptionTrend:
    """
    Assumption trend definition.

    Parameters
    ----------
    variable : str
        Variable name.
    annual_rate : float
        Target annual rate.
    method : str, default='exponential'
        Projection method: exponential, linear, or step.
    comment : str
        Optional description.
    """
    variable: str
    annual_rate: float
    method: str = "exponential"
    comment: str = ""


class AssumptionProjector:
    """
    Applies assumption trend definitions to data for projection.

    Parameters
    ----------
    base_year : int
        Origin year for projections.
    target_year : int
        Year to project to.

    Attributes
    ----------
    trends : Dict[str, AssumptionTrend]
        Trend definitions keyed by variable.
    """
    VALID_METHODS = {"exponential", "linear", "step"}

    def __init__(self, base_year: int, target_year: int):
        self.base_year = int(base_year)
        self.target_year = int(target_year)
        self.trends: Dict[str, AssumptionTrend] = {}

    def add_trend(self, variable: str, annual_rate: float, method: str = "exponential", comment: str = "") -> None:
        """add_trend method.

        Parameters
        ----------
        variable : str
            Description of variable.
        annual_rate : float
            Description of annual_rate.
        method : str
            Description of method.
        comment : str
            Description of comment.

        Returns
        -------
        None
            Method return value.

        Raises
        ------
        ValueError
            Raised when an error condition occurs."""
        if method not in self.VALID_METHODS:
            raise ValueError(f"Invalid method '{method}'. Choose from {sorted(self.VALID_METHODS)}")

        try:
            annual_rate = float(annual_rate)
        except Exception as e:
            raise ValueError(f"annual_rate must be numeric, got {annual_rate!r}") from e

        self.trends[variable] = AssumptionTrend(variable, annual_rate, method, comment)

    def _get_years(self, dates: pd.Series) -> np.ndarray:
        if pd.api.types.is_integer_dtype(dates) or pd.api.types.is_float_dtype(dates):
            # treat numeric year values directly
            years = dates.astype(float)
        else:
            dates = pd.to_datetime(dates, errors="coerce")
            years = dates.dt.year.astype(float)

        years = years.fillna(self.base_year)
        return (self.target_year - years).values

    def _project_value(self, value: Union[pd.Series, np.ndarray, float], rate: float, years: np.ndarray, method: str) -> np.ndarray:
        if method == "exponential":
            return value * np.power(1.0 + rate, years)
        if method == "linear":
            return value * (1.0 + rate * years)
        if method == "step":
            return value * np.power(1.0 + rate, np.floor(years))

        raise ValueError(f"Unsupported method '{method}'")

    def project_column(self, data: pd.DataFrame, col: str, date_col: str) -> pd.Series:
        """project_column method.

        Parameters
        ----------
        data : pd.DataFrame
            Description of data.
        col : str
            Description of col.
        date_col : str
            Description of date_col.

        Returns
        -------
        pd.Series
            Method return value.

        Raises
        ------
        KeyError
            Raised when an error condition occurs."""
        if col not in data.columns:
            raise KeyError(f"Column '{col}' not found in data")
        if date_col not in data.columns:
            raise KeyError(f"Date column '{date_col}' not found in data")

        if col not in self.trends:
            raise KeyError(f"No trend defined for variable '{col}'")

        trend = self.trends[col]
        values = data[col].astype(float)

        years = self._get_years(data[date_col])
        projected = self._project_value(values.to_numpy(), trend.annual_rate, years, trend.method)

        return pd.Series(projected, index=data.index, name=f"{col}_projected")

    def apply_all(self, data: pd.DataFrame, date_col: str, inplace: bool = False) -> pd.DataFrame:
        """apply_all method.

        Parameters
        ----------
        data : pd.DataFrame
            Description of data.
        date_col : str
            Description of date_col.
        inplace : bool
            Description of inplace.

        Returns
        -------
        pd.DataFrame
            Method return value.

        Raises
        ------
        KeyError
            Raised when an error condition occurs."""
        if date_col not in data.columns:
            raise KeyError(f"Date column '{date_col}' not found in data")

        df = data if inplace else data.copy(deep=True)

        for var, trend in self.trends.items():
            if var in df.columns:
                df[f"{var}_projected"] = self.project_column(df, var, date_col)

        return df

    def assumption_table(self) -> pd.DataFrame:
        """assumption_table method.

        Returns
        -------
        pd.DataFrame
            Method return value.

        Raises
        ------
        ValueError, TypeError or RuntimeError on invalid input.
            Raised when an error condition occurs."""
        rows = []
        for trend in self.trends.values():
            rows.append({
                "variable": trend.variable,
                "annual_rate": trend.annual_rate,
                "method": trend.method,
                "comment": trend.comment,
            })

        return pd.DataFrame(rows)

    def save_assumptions(self, path: Union[str, Path]) -> None:
        """save_assumptions method.

        Parameters
        ----------
        path : Union[str, Path]
            Description of path.

        Returns
        -------
        None
            Method return value.

        Raises
        ------
        ValueError, TypeError or RuntimeError on invalid input.
            Raised when an error condition occurs."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload: Dict[str, Any] = {
            "base_year": int(self.base_year),
            "target_year": int(self.target_year),
            "trends": [trend.__dict__ for trend in self.trends.values()],
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load_assumptions(cls, path: Union[str, Path]) -> "AssumptionProjector":
        """load_assumptions method.

        Parameters
        ----------
        cls : Any
            Description of cls.
        path : Union[str, Path]
            Description of path.

        Returns
        -------
        'AssumptionProjector'
            Method return value.

        Raises
        ------
        FileNotFoundError
            Raised when an error condition occurs."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Assumption file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        projector = cls(payload.get("base_year"), payload.get("target_year"))
        for trend_data in payload.get("trends", []):
            projector.add_trend(
                trend_data["variable"],
                trend_data["annual_rate"],
                trend_data.get("method", "exponential"),
                trend_data.get("comment", ""),
            )

        return projector


class InflationAdjuster(AssumptionProjector):
    """InflationAdjuster class in ActuaFlow."""
    def add_severity_inflation(self, rate: float, comment: str = "") -> None:
        """add_severity_inflation method.

        Parameters
        ----------
        rate : float
            Description of rate.
        comment : str
            Description of comment.

        Returns
        -------
        None
            Method return value.

        Raises
        ------
        ValueError, TypeError or RuntimeError on invalid input.
            Raised when an error condition occurs."""
        self.add_trend("severity", rate, method="exponential", comment=comment)

    def add_frequency_trend(self, rate: float, comment: str = "") -> None:
        """add_frequency_trend method.

        Parameters
        ----------
        rate : float
            Description of rate.
        comment : str
            Description of comment.

        Returns
        -------
        None
            Method return value.

        Raises
        ------
        ValueError, TypeError or RuntimeError on invalid input.
            Raised when an error condition occurs."""
        self.add_trend("frequency", rate, method="exponential", comment=comment)

    def adjust_for_cpi(self, data: pd.DataFrame, loss_col: str, cpi_series: pd.Series, date_col: str) -> pd.Series:
        """adjust_for_cpi method.

        Parameters
        ----------
        data : pd.DataFrame
            Description of data.
        loss_col : str
            Description of loss_col.
        cpi_series : pd.Series
            Description of cpi_series.
        date_col : str
            Description of date_col.

        Returns
        -------
        pd.Series
            Method return value.

        Raises
        ------
        KeyError
            Raised when an error condition occurs.
        ValueError
            Raised when an error condition occurs."""
        if loss_col not in data.columns:
            raise KeyError(f"Loss column '{loss_col}' not found in data")
        if date_col not in data.columns:
            raise KeyError(f"Date column '{date_col}' not found in data")

        if not isinstance(cpi_series, pd.Series):
            raise ValueError("cpi_series must be a pandas Series")

        base_cpi = None
        if cpi_series.index.dtype.kind in "Mm":
            years = pd.to_datetime(cpi_series.index).year
            cpi_by_year = cpi_series.copy()
            cpi_by_year.index = years
            base_cpi = cpi_by_year.get(self.base_year)
        elif cpi_series.index.dtype.kind in "iu":
            cpi_by_year = cpi_series
            base_cpi = cpi_by_year.get(self.base_year)
        else:
            try:
                years = pd.to_datetime(cpi_series.index).year
                cpi_by_year = cpi_series.copy()
                cpi_by_year.index = years
                base_cpi = cpi_by_year.get(self.base_year)
            except Exception:
                raise ValueError("cpi_series index must be a numeric year or datetime-like")

        if base_cpi is None or base_cpi == 0:
            raise ValueError("Cannot adjust for CPI: base year CPI is missing or zero")

        date_idx = pd.to_datetime(data[date_col], errors="coerce")
        year_idx = date_idx.dt.year

        cpi_lookup = cpi_by_year.reindex(year_idx)
        factor = cpi_lookup / float(base_cpi)

        return pd.Series(data[loss_col].astype(float).to_numpy() * factor.to_numpy(), index=data.index)
