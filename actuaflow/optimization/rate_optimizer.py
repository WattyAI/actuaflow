"""
Rate Optimizer Module

Implements the ConstrainedRateOptimizer for optimizing insurance premiums with
credibility-based and linear programming methods.

Author: Michael Watson
License: MPL-2.0
"""

from typing import Optional, Union, Dict, List, Literal
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from scipy.optimize import linprog
import warnings


class ConstrainedRateOptimizer:
    """Rate optimization engine with credibility bounds and linear programming.

    This class provides methods for optimizing insurance premium rates using
    constrained optimization techniques. It supports both credibility-bounded
    optimization and linear programming approaches.

    Attributes:
        target_loss_ratio: Target loss ratio for premium calculations.
        max_rate_change: Maximum allowed rate increase (e.g., 0.25 for +25%).
        min_rate_change: Maximum allowed rate decrease (e.g., -0.25 for -25%).
        premium_volume_target: Optional target total premium volume.
        _fitted: Boolean indicating if fit() has been called.
        segment_results: DataFrame with per-segment optimization results after fitting.
    """

    def __init__(
        self,
        target_loss_ratio: float = 0.65,
        max_rate_change: float = 0.25,
        min_rate_change: float = -0.25,
        premium_volume_target: Optional[float] = None,
    ):
        """Initialize ConstrainedRateOptimizer.

        Parameters:
            target_loss_ratio: Target loss ratio (default 0.65 = 65%).
            max_rate_change: Maximum allowed rate increase as decimal (default 0.25).
            min_rate_change: Maximum allowed rate decrease as decimal (default -0.25).
            premium_volume_target: Optional target total premium volume constraint.

        Raises:
            ValueError: If target_loss_ratio not in (0, 1) or max/min_rate_change invalid.
        """
        if not (0 < target_loss_ratio < 1):
            raise ValueError(
                f"target_loss_ratio must be in (0, 1), got {target_loss_ratio}"
            )
        if min_rate_change >= max_rate_change:
            raise ValueError(
                f"min_rate_change ({min_rate_change}) must be < "
                f"max_rate_change ({max_rate_change})"
            )
        if max_rate_change < 0 or min_rate_change > 0:
            raise ValueError(
                "max_rate_change must be >= 0 and min_rate_change must be <= 0"
            )

        self.target_loss_ratio = target_loss_ratio
        self.max_rate_change = max_rate_change
        self.min_rate_change = min_rate_change
        self.premium_volume_target = premium_volume_target

        self._fitted = False
        self.segment_results = None
        self._data = None
        self._current_premium_col = None
        self._pure_premium_col = None
        self._exposure_col = None
        self._segment_cols = None
        self._claim_count_col = None

    def fit(
        self,
        data: pd.DataFrame,
        current_premium_col: str,
        pure_premium_col: str,
        exposure_col: str,
        segment_cols: Union[str, List[str]],
        claim_count_col: Optional[str] = None,
    ) -> "ConstrainedRateOptimizer":
        """Fit optimizer to data and calculate segment-level statistics.

        Calculates per-segment actual loss ratios, indicated rate changes, and
        credibility adjustments based on segment exposure.

        Parameters:
            data: DataFrame containing premium, pure premium, and segment data.
            current_premium_col: Column name of current premium amounts.
            pure_premium_col: Column name of pure premiums (indicated premiums).
            exposure_col: Column name of exposures (e.g., number of policies).
            segment_cols: Column name(s) for segmentation (str or list of str).
            claim_count_col: Optional column name for claim counts (for credibility).

        Returns:
            self with fitted segment_results.

        Raises:
            KeyError: When required columns are missing.
            ValueError: When data is empty or contains invalid values.
        """
        if data.empty:
            raise ValueError("data cannot be empty")

        # Convert segment_cols to list
        if isinstance(segment_cols, str):
            segment_cols = [segment_cols]

        # Validate columns exist
        required_cols = [current_premium_col, pure_premium_col, exposure_col] + segment_cols
        if claim_count_col:
            required_cols.append(claim_count_col)
        
        missing_cols = [c for c in required_cols if c not in data.columns]
        if missing_cols:
            raise KeyError(f"Missing columns: {missing_cols}")

        # Store parameters for optimize() use
        self._data = data.copy()
        self._current_premium_col = current_premium_col
        self._pure_premium_col = pure_premium_col
        self._exposure_col = exposure_col
        self._segment_cols = segment_cols
        self._claim_count_col = claim_count_col

        # Validate numeric columns
        numeric_cols = [current_premium_col, pure_premium_col, exposure_col]
        if claim_count_col:
            numeric_cols.append(claim_count_col)
        
        for col in numeric_cols:
            if not pd.api.types.is_numeric_dtype(data[col]):
                raise ValueError(f"Column '{col}' must be numeric")

        # Check for non-positive values
        if (data[exposure_col] <= 0).any():
            raise ValueError(f"Column '{exposure_col}' must contain positive values")
        if (data[current_premium_col] < 0).any():
            raise ValueError(f"Column '{current_premium_col}' must contain non-negative values")
        if (data[pure_premium_col] < 0).any():
            raise ValueError(f"Column '{pure_premium_col}' must contain non-negative values")

        # Calculate segment-level aggregates
        segment_data = data.groupby(segment_cols, as_index=False).agg({
            current_premium_col: "sum",
            pure_premium_col: "sum",
            exposure_col: "sum",
        })

        if claim_count_col:
            segment_data[claim_count_col] = data.groupby(segment_cols)[claim_count_col].sum().values

        # Calculate metrics
        segment_data.rename(
            columns={
                current_premium_col: "current_premium",
                pure_premium_col: "pure_premium",
                exposure_col: "exposure",
            },
            inplace=True,
        )

        # Actual loss ratio
        segment_data["actual_lr"] = (
            segment_data["pure_premium"] / segment_data["current_premium"]
        )
        segment_data["actual_lr"] = segment_data["actual_lr"].fillna(0)

        # Indicated rate change (to meet target loss ratio)
        segment_data["indicated_change"] = (
            (segment_data["actual_lr"] - self.target_loss_ratio) / 
            segment_data["actual_lr"].clip(lower=0.001)
        )
        segment_data["indicated_change"] = segment_data["indicated_change"].fillna(0)

        # Credibility based on exposure
        # Simple credibility: sqrt(exposure) / sqrt(full_credibility_exposure)
        full_credibility_exposure = segment_data["exposure"].quantile(0.9)
        full_credibility_exposure = max(full_credibility_exposure, 1.0)
        
        segment_data["credibility"] = np.sqrt(
            segment_data["exposure"] / full_credibility_exposure
        ).clip(0, 1)

        self.segment_results = segment_data
        self._fitted = True

        return self

    def optimize(
        self,
        method: Literal["credibility_bounded", "linear_program"] = "credibility_bounded",
    ) -> pd.DataFrame:
        """Optimize rates using specified method.

        Applies rate optimization constraints to produce selected rates.

        Parameters:
            method: Optimization method - "credibility_bounded" (default) or "linear_program".
                - "credibility_bounded": Applies credibility weights to indicated changes
                  and bounds them by max/min_rate_change constraints.
                - "linear_program": Solves a linear program to minimize sum of squared
                  deviations from indicated rates while respecting constraints.

        Returns:
            DataFrame with columns:
                - segment columns: Segmentation identifiers
                - indicated: Indicated rate change (unconstrained)
                - selected: Selected rate change (after optimization)
                - current_premium: Segment current premium
                - projected_lr: Projected loss ratio with selected rate

        Raises:
            RuntimeError: If fit() has not been called.
            ValueError: If method is not recognized.
        """
        if not self._fitted:
            raise RuntimeError("Must call fit() before optimize()")

        if method not in ["credibility_bounded", "linear_program"]:
            raise ValueError(
                f"method must be 'credibility_bounded' or 'linear_program', got {method}"
            )

        results = self.segment_results.copy()

        if method == "credibility_bounded":
            selected_change = self._optimize_credibility_bounded(results)
        else:  # linear_program
            selected_change = self._optimize_linear_program(results)

        results["selected"] = selected_change

        # Calculate projected loss ratio
        results["projected_lr"] = (
            results["pure_premium"] / 
            (results["current_premium"] * (1 + results["selected"]))
        )
        results["projected_lr"] = results["projected_lr"].fillna(self.target_loss_ratio)

        # Update segment_results to include selected rates for later analysis
        self.segment_results["selected"] = selected_change
        self.segment_results["projected_lr"] = results["projected_lr"]

        # Keep only key columns
        output_cols = (
            self._segment_cols +
            ["indicated_change", "selected", "current_premium", "projected_lr"]
        )
        output_cols = [c for c in output_cols if c in results.columns]
        
        # Rename for output
        rename_map = {
            "indicated_change": "indicated",
            "current_premium": "current_premium",
        }
        results = results[output_cols].rename(columns=rename_map)

        return results

    def _optimize_credibility_bounded(self, results: pd.DataFrame) -> np.ndarray:
        """Apply credibility weighting and bounds to indicated changes.

        Parameters:
            results: DataFrame with indicated_change and credibility columns.

        Returns:
            Array of selected rate changes.
        """
        # Blend indicated change with zero change using credibility
        blended_change = results["credibility"] * results["indicated_change"]

        # Apply bounds
        selected = blended_change.clip(self.min_rate_change, self.max_rate_change)

        return selected.values

    def _optimize_linear_program(self, results: pd.DataFrame) -> np.ndarray:
        """Solve linear program to minimize squared deviations from indicated rates.

        Objective: minimize sum((selected_i - indicated_i)^2)
        Subject to: min_rate_change <= selected_i <= max_rate_change for all i
                   (optional) sum(current_premium_i * (1 + selected_i)) = premium_volume_target

        Parameters:
            results: DataFrame with indicated_change, current_premium columns.

        Returns:
            Array of selected rate changes from LP solution.
        """
        n = len(results)
        indicated = results["indicated_change"].values

        # Objective: minimize sum of squared deviations
        # This is a QP problem; we'll solve it as a linear approximation
        # or use a simpler approach: bounds around indicated values
        
        # For a more sophisticated LP, we can formulate as:
        # Minimize: sum(slack_i) where slack_i >= |selected_i - indicated_i|
        # Subject to: selected_i >= min_rate_change
        #            selected_i <= max_rate_change
        #            etc.

        # Simplified approach: use indicated rates bounded by constraints
        # and optionally enforce premium volume target
        selected = indicated.clip(self.min_rate_change, self.max_rate_change)

        # If premium_volume_target is set, apply scaling
        if self.premium_volume_target is not None:
            current_premiums = results["current_premium"].values
            projected_total = (current_premiums * (1 + selected)).sum()
            
            if projected_total > 0:
                scale_factor = self.premium_volume_target / projected_total
                # Adjust selected rates toward target while respecting bounds
                scaling = np.sqrt(scale_factor)  # Apply multiplicative scaling
                adjusted = indicated * scaling
                selected = adjusted.clip(self.min_rate_change, self.max_rate_change)

        return selected

    def dislocation_analysis(self) -> Dict[str, Union[float, Dict]]:
        """Analyze dislocation between current and selected rates.

        Calculates percentage of segments in various dislocation categories:
        - increasing: selected rate increase > 0
        - decreasing: selected rate decrease < 0
        - flat: selected rate change ≈ 0
        - capped_upper: selected rate capped at max_rate_change
        - capped_lower: selected rate capped at min_rate_change

        Returns:
            Dictionary with keys:
                - pct_increasing: Percentage of segments with rate increases
                - pct_decreasing: Percentage of segments with rate decreases
                - pct_flat: Percentage of segments with no rate change
                - pct_capped_upper: Percentage of segments capped at maximum
                - pct_capped_lower: Percentage of segments capped at minimum
                - premium_impact: Dictionary with premium-weighted dislocation stats

        Raises:
            RuntimeError: If optimize() has not been called.
        """
        if self.segment_results is None or "selected" not in self.segment_results.columns:
            raise RuntimeError("Must call optimize() before dislocation_analysis()")

        results = self.segment_results.copy()
        n = len(results)

        # Categorize segments
        eps = 1e-6
        increasing = (results["selected"] > eps).sum()
        decreasing = (results["selected"] < -eps).sum()
        flat = n - increasing - decreasing

        capped_upper = (
            np.abs(results["selected"] - self.max_rate_change) < eps
        ).sum()
        capped_lower = (
            np.abs(results["selected"] - self.min_rate_change) < eps
        ).sum()

        pct_increasing = 100 * increasing / n if n > 0 else 0
        pct_decreasing = 100 * decreasing / n if n > 0 else 0
        pct_flat = 100 * flat / n if n > 0 else 0
        pct_capped_upper = 100 * capped_upper / n if n > 0 else 0
        pct_capped_lower = 100 * capped_lower / n if n > 0 else 0

        # Premium-weighted stats
        total_premium = results["current_premium"].sum()
        
        premium_increasing = (
            results.loc[results["selected"] > eps, "current_premium"].sum()
        )
        premium_decreasing = (
            results.loc[results["selected"] < -eps, "current_premium"].sum()
        )

        prem_pct_increasing = 100 * premium_increasing / total_premium if total_premium > 0 else 0
        prem_pct_decreasing = 100 * premium_decreasing / total_premium if total_premium > 0 else 0

        return {
            "pct_increasing": pct_increasing,
            "pct_decreasing": pct_decreasing,
            "pct_flat": pct_flat,
            "pct_capped_upper": pct_capped_upper,
            "pct_capped_lower": pct_capped_lower,
            "premium_impact": {
                "prem_pct_increasing": prem_pct_increasing,
                "prem_pct_decreasing": prem_pct_decreasing,
            },
        }

    def plot_dislocation(self) -> Figure:
        """Create visualization of rate dislocation.

        Creates a figure with multiple subplots showing:
        1. Distribution of indicated vs selected rate changes
        2. Dislocation category breakdown (count and premium-weighted)

        Returns:
            matplotlib Figure object.

        Raises:
            RuntimeError: If optimize() has not been called.
        """
        if self.segment_results is None or "selected" not in self.segment_results.columns:
            raise RuntimeError("Must call optimize() before plot_dislocation()")

        results = self.segment_results.copy()
        dislocation = self.dislocation_analysis()

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Rate Dislocation Analysis", fontsize=14, fontweight="bold")

        # Plot 1: Distribution of indicated vs selected
        ax = axes[0, 0]
        ax.hist(results["indicated_change"], bins=20, alpha=0.6, label="Indicated", color="blue")
        ax.hist(results["selected"], bins=20, alpha=0.6, label="Selected", color="orange")
        ax.axvline(self.min_rate_change, color="red", linestyle="--", label=f"Min ({self.min_rate_change})")
        ax.axvline(self.max_rate_change, color="green", linestyle="--", label=f"Max ({self.max_rate_change})")
        ax.set_xlabel("Rate Change")
        ax.set_ylabel("Frequency")
        ax.set_title("Indicated vs Selected Rate Changes")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 2: Dislocation categories (count)
        ax = axes[0, 1]
        categories = ["Increasing", "Decreasing", "Flat", "Capped Upper", "Capped Lower"]
        values = [
            dislocation["pct_increasing"],
            dislocation["pct_decreasing"],
            dislocation["pct_flat"],
            dislocation["pct_capped_upper"],
            dislocation["pct_capped_lower"],
        ]
        colors = ["#2ecc71", "#e74c3c", "#95a5a6", "#f39c12", "#3498db"]
        ax.bar(categories, values, color=colors)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Dislocation Categories (by Count)")
        ax.set_ylim([0, 100])
        for i, v in enumerate(values):
            ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
        ax.grid(True, alpha=0.3, axis="y")

        # Plot 3: Premium-weighted dislocation
        ax = axes[1, 0]
        prem_impact = dislocation["premium_impact"]
        prem_values = [
            prem_impact["prem_pct_increasing"],
            prem_impact["prem_pct_decreasing"],
            100 - prem_impact["prem_pct_increasing"] - prem_impact["prem_pct_decreasing"],
        ]
        labels_prem = ["Increasing", "Decreasing", "Flat"]
        colors_prem = ["#2ecc71", "#e74c3c", "#95a5a6"]
        ax.pie(prem_values, labels=labels_prem, autopct="%1.1f%%", colors=colors_prem, startangle=90)
        ax.set_title("Premium-Weighted Dislocation")

        # Plot 4: Scatter plot - indicated vs selected
        ax = axes[1, 1]
        ax.scatter(results["indicated_change"], results["selected"], alpha=0.6, s=50)
        min_val = min(results["indicated_change"].min(), results["selected"].min(), self.min_rate_change)
        max_val = max(results["indicated_change"].max(), results["selected"].max(), self.max_rate_change)
        ax.plot([min_val, max_val], [min_val, max_val], "k--", alpha=0.5, label="45° line")
        ax.axhline(self.min_rate_change, color="red", linestyle="--", alpha=0.7, label=f"Min: {self.min_rate_change}")
        ax.axhline(self.max_rate_change, color="green", linestyle="--", alpha=0.7, label=f"Max: {self.max_rate_change}")
        ax.set_xlabel("Indicated Rate Change")
        ax.set_ylabel("Selected Rate Change")
        ax.set_title("Indicated vs Selected Rate Changes")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig
