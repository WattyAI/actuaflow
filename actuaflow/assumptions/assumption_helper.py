"""
Assumption Helper Module

Utilities for assumption trend fitting and diagnostics within ActuaFlow.

Provides:
- Trend estimation from historical data
- Statistical checks and sensitivity computations
- Plotting and visualization helpers

Author: Michael Watson
License: MPL-2.0
"""

from dataclasses import dataclass
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class AssumptionHelper:
    """
    Assumption helper class.

    High-level helper for trend fitting and assumption transforms.

    Methods
    -------
    fit_trend
        Fit trend for a value over time with optional weighting.
    """

    @staticmethod
    def fit_trend(data: pd.DataFrame, value_col: str, date_col: str, weight_col: Optional[str] = None) -> Dict[str, float]:
        """fit_trend method.

        Parameters
        ----------
        data : pd.DataFrame
            Description of data.
        value_col : str
            Description of value_col.
        date_col : str
            Description of date_col.
        weight_col : Optional[str]
            Description of weight_col.

        Returns
        -------
        Dict[str, float]
            Method return value.

        Raises
        ------
        KeyError
            Raised when an error condition occurs.
        ValueError
            Raised when an error condition occurs."""
        if value_col not in data.columns or date_col not in data.columns:
            raise KeyError("value_col and date_col must exist in data")

        df = data[[value_col, date_col]].dropna().copy()
        if len(df) < 3:
            raise ValueError("Not enough observations for trend fitting")

        if pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df["year"] = pd.to_datetime(df[date_col]).dt.year.astype(float)
        else:
            df["year"] = pd.to_numeric(df[date_col], errors="coerce").astype(float)

        df = df.dropna(subset=["year", value_col])
        if len(df) < 3:
            raise ValueError("Not enough valid observations for trend fitting")

        y = df[value_col].astype(float)
        X = sm.add_constant(df["year"])

        ols_model = sm.OLS(y, X).fit()
        if weight_col and weight_col in data.columns:
            w = data.loc[df.index, weight_col].astype(float)
            wls_model = sm.WLS(y, X, weights=w).fit()
        else:
            wls_model = ols_model

        fitted_ols = ols_model.predict(X)
        fitted_wls = wls_model.predict(X)

        def avg_annual_rate(vec):
            """avg_annual_rate method.

            Parameters
            ----------
            vec : Any
                Description of vec.

            Returns
            -------
            Any
                Method return value.

            Raises
            ------
            ValueError, TypeError or RuntimeError on invalid input.
                Raised when an error condition occurs."""
            pct_changes = np.diff(vec) / vec[:-1]
            return float(np.nanmean(pct_changes)) if len(pct_changes) > 0 else 0.0

        ols_rate = avg_annual_rate(fitted_ols)
        wls_rate = avg_annual_rate(fitted_wls)

        # ETS: simple exponential smoothing
        alpha = 0.5
        ets = y.ewm(alpha=alpha, adjust=False).mean()
        ets_rate = avg_annual_rate(ets.to_numpy())

        # Rolling 3-year trend: average yearly change on 3-yr rolling mean
        if len(y) >= 3:
            roll = y.rolling(3, min_periods=3).mean().dropna().to_numpy()
            roll_rate = avg_annual_rate(roll) if len(roll) > 1 else 0.0
        else:
            roll_rate = 0.0

        rates = {
            "ols_rate": float(ols_rate),
            "wls_rate": float(wls_rate),
            "ets_rate": float(ets_rate),
            "rolling_3yr_rate": float(roll_rate),
        }

        # Recommendation by lowest variance to rate
        rate_values = np.array([ols_rate, wls_rate, ets_rate, roll_rate], dtype=float)
        abs_vals = np.abs(rate_values)
        best_index = int(np.nanargmin(abs_vals)) if abs_vals.size else 0
        methods = ["ols_rate", "wls_rate", "ets_rate", "rolling_3yr_rate"]

        rates["recommendation"] = methods[best_index]
        return rates

    @staticmethod
    def sensitivity_table(base_rate: float, n_years: int = 5, range_pct: float = 0.30) -> pd.DataFrame:
        """sensitivity_table method.

        Parameters
        ----------
        base_rate : float
            Description of base_rate.
        n_years : int
            Description of n_years.
        range_pct : float
            Description of range_pct.

        Returns
        -------
        pd.DataFrame
            Method return value.

        Raises
        ------
        ValueError
            Raised when an error condition occurs."""
        if n_years < 1:
            raise ValueError("n_years must be >= 1")
        if not (0 <= range_pct <= 1):
            raise ValueError("range_pct must be between 0 and 1")

        scenario_factors = np.linspace(1 - range_pct, 1 + range_pct, 7)
        rows = []

        for factor in scenario_factors:
            rate = float(base_rate * factor)
            projections = {f"year_{i}": (1 + rate) ** i for i in range(1, n_years + 1)}
            row = {"rate": rate}
            row.update(projections)
            rows.append(row)

        return pd.DataFrame(rows)

    @staticmethod
    def suggest_credibility_weight(n_years_data: int, line_of_business: str = "auto") -> Dict[str, float]:
        """suggest_credibility_weight method.

        Parameters
        ----------
        n_years_data : int
            Description of n_years_data.
        line_of_business : str
            Description of line_of_business.

        Returns
        -------
        Dict[str, float]
            Method return value.

        Raises
        ------
        ValueError, TypeError or RuntimeError on invalid input.
            Raised when an error condition occurs."""
        if n_years_data >= 10:
            w = 0.90
        elif n_years_data >= 7:
            w = 0.80
        elif n_years_data >= 5:
            w = 0.70
        elif n_years_data >= 3:
            w = 0.50
        else:
            w = 0.25

        return {
            "n_years_data": int(n_years_data),
            "line_of_business": line_of_business,
            "credibility_weight": w,
        }

    @staticmethod
    def volatility_test(data: pd.DataFrame, value_col: str, date_col: str, n_windows: int = 3) -> Dict[str, float]:
        """volatility_test method.

        Parameters
        ----------
        data : pd.DataFrame
            Description of data.
        value_col : str
            Description of value_col.
        date_col : str
            Description of date_col.
        n_windows : int
            Description of n_windows.

        Returns
        -------
        Dict[str, float]
            Method return value.

        Raises
        ------
        KeyError
            Raised when an error condition occurs.
        ValueError
            Raised when an error condition occurs."""
        if value_col not in data.columns or date_col not in data.columns:
            raise KeyError("value_col and date_col must exist in data")

        df = data[[value_col, date_col]].dropna().copy()
        if len(df) < n_windows * 2:
            raise ValueError("Not enough data for the requested number of windows")

        if pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df["year"] = pd.to_datetime(df[date_col]).dt.year
        else:
            df["year"] = pd.to_numeric(df[date_col], errors="coerce")

        df = df.dropna(subset=["year", value_col]).sort_values(by="year")
        years = df["year"].astype(float).to_numpy()
        values = df[value_col].astype(float).to_numpy()

        n = len(values)
        window_size = n // n_windows
        if window_size < 2:
            raise ValueError("Insufficient data per window")

        window_trends = []
        for i in range(n_windows):
            start = i * window_size
            end = len(values) if i == n_windows - 1 else (i + 1) * window_size
            w_vals = values[start:end]
            w_years = years[start:end]
            if len(w_vals) < 2:
                continue
            rate = (w_vals[-1] / w_vals[0]) ** (1.0 / (w_years[-1] - w_years[0])) - 1 if w_years[-1] != w_years[0] else 0.0
            window_trends.append(rate)

        window_trends = np.array(window_trends, dtype=float)
        if window_trends.size == 0:
            raise ValueError("No valid windows for volatility test")

        mean_t = float(window_trends.mean())
        std_t = float(window_trends.std(ddof=0))
        cv = float(std_t / mean_t) if mean_t != 0 else float('inf')

        return {
            "window_trends": window_trends.tolist(),
            "mean_trend": mean_t,
            "std_trend": std_t,
            "cv": cv,
            "stable": cv < 0.20,
        }

    @staticmethod
    def plot_trend_fit(data: pd.DataFrame, value_col: str, date_col: str):
        """plot_trend_fit method.

        Parameters
        ----------
        data : pd.DataFrame
            Description of data.
        value_col : str
            Description of value_col.
        date_col : str
            Description of date_col.

        Returns
        -------
        Any
            Method return value.

        Raises
        ------
        KeyError
            Raised when an error condition occurs."""
        if value_col not in data.columns or date_col not in data.columns:
            raise KeyError("value_col and date_col must exist in data")

        df = data[[value_col, date_col]].dropna().copy()
        if pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df["year"] = pd.to_datetime(df[date_col]).dt.year.astype(float)
        else:
            df["year"] = pd.to_numeric(df[date_col], errors="coerce").astype(float)

        df = df.dropna(subset=["year", value_col]).sort_values(by="year")
        y = df[value_col].astype(float)
        X = sm.add_constant(df["year"])

        ols_model = sm.OLS(y, X).fit()
        fitted = ols_model.predict(X)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(df["year"], y, marker="o", linestyle="-", label="Observed")
        ax.plot(df["year"], fitted, linestyle="--", label="OLS Fit")
        ax.set_xlabel("Year")
        ax.set_ylabel(value_col)
        ax.set_title(f"Trend Fit: {value_col} over time")
        ax.legend()

        return fig
