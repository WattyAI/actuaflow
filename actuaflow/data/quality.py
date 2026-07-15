"""Data quality and preprocessing helpers for ActuaFlow.

This module implements data quality checks, outlier handling, factor
consolidation, leakage diagnostics, and basic auto-imputation.

Author: Michael Watson
License: MPL-2.0
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from actuaflow.exceptions import InvalidDataTypeError, InvalidValueError

logger = logging.getLogger(__name__)


class DataQualityChecker:
    """Assess dataset quality and support preprocessing decisions."""

    def __init__(self, data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise InvalidDataTypeError("data must be a pandas DataFrame")
        self.data = data.copy()

    def missing_value_report(self) -> pd.DataFrame:
        """Produce a missing value summary with a recommended action."""
        missing = self.data.isnull().sum()
        total = len(self.data)
        report = []
        for column, count in missing.items():
            pct = float(count) / total if total > 0 else 0.0
            if pct < 0.05:
                action = "impute"
            elif pct < 0.30:
                action = "flag"
            else:
                action = "drop"
            report.append({
                "column": column,
                "missing_count": int(count),
                "missing_pct": round(pct, 4),
                "recommended_action": action,
            })

        return pd.DataFrame(report)

    def outlier_report(
        self,
        numeric_cols: Optional[Sequence[str]] = None,
        method: str = "iqr",
        threshold: float = 3.0,
    ) -> pd.DataFrame:
        """Return an outlier summary for numeric columns."""
        if numeric_cols is None:
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        report = []

        for col in numeric_cols:
            if col not in self.data.columns:
                continue
            column_data = self.data[col].dropna()
            if len(column_data) == 0:
                continue

            if method == "iqr":
                q1 = column_data.quantile(0.25)
                q3 = column_data.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
            elif method == "zscore":
                mean = column_data.mean()
                std = column_data.std(ddof=0)
                lower = mean - threshold * std
                upper = mean + threshold * std
            else:
                raise InvalidValueError(
                    column="method",
                    constraint="method must be 'iqr' or 'zscore'",
                )

            n_lower = int((column_data < lower).sum())
            n_upper = int((column_data > upper).sum())
            report.append({
                "column": col,
                "method": method,
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "lower_outliers": n_lower,
                "upper_outliers": n_upper,
                "total_outliers": n_lower + n_upper,
            })

        return pd.DataFrame(report)

    def winsorise(
        self,
        col: str,
        lower_pct: float = 0.01,
        upper_pct: float = 0.99,
    ) -> pd.Series:
        """Winsorise a numeric column at the specified quantiles."""
        if col not in self.data.columns:
            raise InvalidValueError(
                column=col,
                constraint=f"Column '{col}' not found in data",
            )
        if not pd.api.types.is_numeric_dtype(self.data[col]):
            raise InvalidValueError(
                column=col,
                constraint="winsorise only applies to numeric columns",
            )

        lower = self.data[col].quantile(lower_pct)
        upper = self.data[col].quantile(upper_pct)
        return self.data[col].clip(lower=lower, upper=upper)

    def factor_consolidation(
        self,
        col: str,
        min_exposure: float = 100.0,
        exposure_col: str = "exposure",
    ) -> pd.Series:
        """Consolidate low-exposure factor levels into an 'other' bucket."""
        if col not in self.data.columns:
            raise InvalidValueError(
                column=col,
                constraint=f"Column '{col}' not found in data",
            )
        if exposure_col not in self.data.columns:
            raise InvalidValueError(
                column=exposure_col,
                constraint=f"Exposure column '{exposure_col}' not found in data",
            )

        exposures = self.data.groupby(col)[exposure_col].sum()
        small_levels = exposures[exposures < min_exposure].index.tolist()
        return self.data[col].where(~self.data[col].isin(small_levels), other="other")

    def auto_bin_continuous(
        self,
        col: str,
        n_bins: int = 10,
        method: str = "quantile",
    ) -> pd.Series:
        """Bin a continuous column automatically using quantile or uniform bins."""
        if col not in self.data.columns:
            raise InvalidValueError(
                column=col,
                constraint=f"Column '{col}' not found in data",
            )
        if not pd.api.types.is_numeric_dtype(self.data[col]):
            raise InvalidValueError(
                column=col,
                constraint="auto_bin_continuous only applies to numeric columns",
            )

        if method == "quantile":
            labels = [f"bin_{i+1}" for i in range(n_bins)]
            return pd.qcut(self.data[col], q=n_bins, labels=labels, duplicates="drop")
        elif method == "uniform":
            labels = [f"bin_{i+1}" for i in range(n_bins)]
            return pd.cut(self.data[col], bins=n_bins, labels=labels, duplicates="drop")
        else:
            raise InvalidValueError(
                column="method",
                constraint="method must be 'quantile' or 'uniform'",
            )

    def leakage_check(
        self,
        target_col: str,
        date_col: str,
        feature_cols: Sequence[str],
    ) -> List[str]:
        """Check for obvious temporal leakage from candidate features."""
        if target_col not in self.data.columns:
            raise InvalidValueError(
                column=target_col,
                constraint=f"Target column '{target_col}' not found",
            )
        if date_col not in self.data.columns:
            raise InvalidValueError(
                column=date_col,
                constraint=f"Date column '{date_col}' not found",
            )

        if not pd.api.types.is_datetime64_any_dtype(self.data[date_col]):
            raise InvalidValueError(
                column=date_col,
                constraint="date_col must be datetime dtype",
            )

        leakage_candidates = []
        sorted_data = self.data.sort_values(date_col)
        for feature in feature_cols:
            if feature not in self.data.columns:
                continue
            if pd.api.types.is_datetime64_any_dtype(self.data[feature]):
                leakage_candidates.append(feature)
                continue
            if self.data[feature].dtype == object:
                continue
            if self.data[feature].isnull().any():
                continue

            corr = sorted_data[target_col].corr(sorted_data[feature])
            if abs(corr) > 0.95:
                leakage_candidates.append(feature)

        return leakage_candidates

    def calibration_curve(
        self,
        predicted: Sequence[float],
        actual: Sequence[float],
        n_bins: int = 10,
    ) -> plt.Figure:
        """Return a calibration curve figure for predicted probabilities or scores."""
        predicted_arr = np.asarray(predicted, dtype=float)
        actual_arr = np.asarray(actual, dtype=float)
        if predicted_arr.shape != actual_arr.shape:
            raise InvalidValueError(
                column="predicted/actual",
                constraint="predicted and actual must have the same length",
            )

        data = pd.DataFrame({"predicted": predicted_arr, "actual": actual_arr})
        data["bin"] = pd.cut(data["predicted"], bins=n_bins, include_lowest=True)
        agg = data.groupby("bin").agg(
            predicted_mean=("predicted", "mean"),
            actual_mean=("actual", "mean"),
            count=("actual", "size"),
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(agg["predicted_mean"], agg["actual_mean"], marker="o", linestyle="-")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
        ax.set_xlabel("Mean predicted")
        ax.set_ylabel("Mean actual")
        ax.set_title("Calibration Curve")
        ax.legend()
        ax.grid(True)
        return fig

    def full_report(self) -> str:
        """Return a short summary report for dataset quality."""
        report = []
        report.append(f"Rows: {len(self.data)}")
        report.append(f"Columns: {len(self.data.columns)}")
        report.append(f"Missing columns: {self.data.columns[self.data.isnull().any()].tolist()}")
        report.append(
            f"Numeric columns: {self.data.select_dtypes(include=[np.number]).columns.tolist()}"
        )
        report.append(
            f"Categorical columns: {self.data.select_dtypes(include=[object, 'category']).columns.tolist()}"
        )
        report.append(
            f"Missing report:\n{self.missing_value_report().to_dict(orient='records')}"
        )
        return "\n".join(report)


class AutoImputer:
    """Simple imputer for common missing value strategies."""

    def fit_transform(
        self,
        data: pd.DataFrame,
        strategy: Optional[Dict[str, str]] = None,
    ) -> pd.DataFrame:
        """Impute missing values using a column-specific strategy."""
        if not isinstance(data, pd.DataFrame):
            raise InvalidDataTypeError("data must be a pandas DataFrame")

        result = data.copy()
        strategy = strategy or {}

        for col in result.columns:
            if not result[col].isnull().any():
                continue

            method = strategy.get(col, "median")
            if method == "median":
                if pd.api.types.is_numeric_dtype(result[col]):
                    fill_value = result[col].median()
                else:
                    fill_value = result[col].mode().iloc[0] if not result[col].mode().empty else ""
            elif method == "mean":
                if not pd.api.types.is_numeric_dtype(result[col]):
                    raise InvalidValueError(
                        column=col,
                        constraint="mean imputation only applies to numeric columns",
                    )
                fill_value = result[col].mean()
            elif method == "mode":
                fill_value = result[col].mode().iloc[0] if not result[col].mode().empty else ""
            elif method == "constant":
                fill_value = strategy.get(f"{col}_fill", 0)
            else:
                raise InvalidValueError(
                    column=col,
                    constraint="strategy must be one of 'mean', 'median', 'mode', or 'constant'",
                )

            result[col] = result[col].fillna(fill_value)

        return result
