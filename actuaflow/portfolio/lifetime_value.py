"""Customer Lifetime Value tools for insurance portfolio analysis.

Implemented as part of ActuaFlow (AR/CA) actuarial analytics.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
from scipy.optimize import brentq


class CustomerLifetimeValue:
    """Customer lifetime value calculator for insurance portfolios."""

    @staticmethod
    def compute_ltv(
        premium: float,
        loss_ratio: float,
        expense_ratio: float,
        retention_curve: Union[pd.Series, Dict[int, float], list, np.ndarray],
        discount_rate: float = 0.0,
        acquisition_cost: float = 0.0,
    ) -> pd.Series:
        """Compute the lifetime value timeline for a policy portfolio.

        LTV formula:
            profit_t = premium * (1 - loss_ratio - expense_ratio) * retention_t
            discounted_profit_t = profit_t / (1 + discount_rate)^t
            ltv_t = cumulative(discounted_profit_t) - acquisition_cost

        Parameters
        ----------
        premium : float
            Annual premium amount.
        loss_ratio : float
            Expected loss ratio (0..1).
        expense_ratio : float
            Expected expense ratio (0..1).
        retention_curve : Series/array-like
            Indexed by years 0..n, retention rates at each year.
        discount_rate : float
            Discount rate per year, default 0.
        acquisition_cost : float
            Upfront acquisition cost to subtract from LTV.

        Returns
        -------
        pd.Series
            Indexed by years, cumulative LTV per year.
        """
        if not 0 <= loss_ratio <= 1:
            raise ValueError("loss_ratio must be between 0 and 1")
        if not 0 <= expense_ratio <= 1:
            raise ValueError("expense_ratio must be between 0 and 1")
        if discount_rate < 0:
            raise ValueError("discount_rate must be non-negative")

        profit_margin = premium * (1.0 - loss_ratio - expense_ratio)
        if profit_margin <= 0:
            # If the underwriting expectation is unprofitable, LTV will be negative
            pass

        if isinstance(retention_curve, (dict, list, np.ndarray)):
            retention_curve = pd.Series(retention_curve)

        if not isinstance(retention_curve, pd.Series):
            raise TypeError("retention_curve must be pd.Series, dict/list/np.ndarray")

        retention_curve = retention_curve.sort_index()
        if retention_curve.index.min() != 0:
            # shift so that first element corresponds to year 0
            retention_curve.index = range(len(retention_curve))

        years = np.asarray(retention_curve.index, dtype=float)
        retention_rates = np.asarray(retention_curve.values, dtype=float)

        cashflows = profit_margin * retention_rates
        discount_factor = np.power(1.0 + discount_rate, years)
        discounted_cashflows = cashflows / discount_factor

        cumulative_npv = np.cumsum(discounted_cashflows) - acquisition_cost
        return pd.Series(cumulative_npv, index=retention_curve.index, name='ltv')

    @staticmethod
    def optimal_acquisition_premium(
        premium: float,
        loss_ratio: float,
        expense_ratio: float,
        retention_curve: Union[pd.Series, Dict[int, float], list, np.ndarray],
        ltv_target: float,
        discount_rate: float = 0.0,
        max_acquisition_cost: Optional[float] = None,
    ) -> float:
        """Find maximum acquisition cost that satisfies LTV target using root-finding.

        Uses scipy.optimize.brentq with a lower bound of 0 and upper bound defined
        by max_acquisition_cost or (present value of expected profits).
        """
        if ltv_target is None:
            raise ValueError("ltv_target is required")

        if max_acquisition_cost is None:
            # approximate upper bound on acquisition cost that still yields non-negative LTV
            ltv_final = CustomerLifetimeValue.compute_ltv(
                premium=premium,
                loss_ratio=loss_ratio,
                expense_ratio=expense_ratio,
                retention_curve=retention_curve,
                discount_rate=discount_rate,
                acquisition_cost=0.0,
            ).iloc[-1]
            max_acquisition_cost = max(1.0, ltv_final * 10)

        def _ltv_minus_target(acq_cost: float) -> float:
            ltv = CustomerLifetimeValue.compute_ltv(
                premium=premium,
                loss_ratio=loss_ratio,
                expense_ratio=expense_ratio,
                retention_curve=retention_curve,
                discount_rate=discount_rate,
                acquisition_cost=acq_cost,
            ).iloc[-1]
            return ltv - ltv_target

        # Ensure sign bracket
        f_low = _ltv_minus_target(0.0)
        f_high = _ltv_minus_target(max_acquisition_cost)

        if f_low < 0:
            raise ValueError("LTV target is lower than zero-cost LTV, cannot reach target")

        if f_high > 0:
            max_acquisition_cost = max_acquisition_cost * 2
            f_high = _ltv_minus_target(max_acquisition_cost)

        acq_cost = brentq(_ltv_minus_target, a=0.0, b=max_acquisition_cost)
        return float(acq_cost)

    @staticmethod
    def retention_curve_from_data(
        data: pd.DataFrame,
        policy_id_col: str,
        year_col: str
    ) -> pd.Series:
        """Build retention curve from policy-year dataset.

        Retention is defined as active policies in year t divided by active in year 0.
        """
        if policy_id_col not in data.columns:
            raise ValueError(f"policy_id_col '{policy_id_col}' not in data")
        if year_col not in data.columns:
            raise ValueError(f"year_col '{year_col}' not in data")

        # Determine unique active policies per year
        counts = data.drop_duplicates([policy_id_col, year_col]).groupby(year_col)[policy_id_col].nunique()
        counts = counts.sort_index()

        if counts.empty:
            raise ValueError("No retention data available")

        initial = counts.iloc[0]
        if initial <= 0:
            raise ValueError("Initial policy count must be positive")

        retention = counts / initial
        return retention.rename('retention')

    @staticmethod
    def ltv_by_segment(
        data: pd.DataFrame,
        segment_cols: Union[str, List[str]],
        premium_col: str,
        loss_ratio_col: str,
        expense_ratio_col: str,
        retention_curve: Union[pd.Series, Dict[int, float], list, np.ndarray],
        discount_rate: float = 0.0,
        acquisition_cost_col: Optional[str] = None,
        acquisition_cost: float = 0.0,
    ) -> pd.DataFrame:
        """Compute LTV by specified segments.

        The model uses average premium/loss/expense ratios by segment and a shared
        retention curve. Acquisition cost can be passed explicitly or via column.
        """
        if isinstance(segment_cols, str):
            segment_cols = [segment_cols]

        for col in segment_cols + [premium_col, loss_ratio_col, expense_ratio_col]:
            if col not in data.columns:
                raise ValueError(f"Column '{col}' not found in data")

        group = data.groupby(segment_cols).agg(
            premium_mean=(premium_col, 'mean'),
            loss_ratio_mean=(loss_ratio_col, 'mean'),
            expense_ratio_mean=(expense_ratio_col, 'mean'),
        )

        if acquisition_cost_col is not None:
            if acquisition_cost_col not in data.columns:
                raise ValueError(f"acquisition_cost_col '{acquisition_cost_col}' not in data")
            group['acquisition_cost'] = data.groupby(segment_cols)[acquisition_cost_col].mean()
        else:
            group['acquisition_cost'] = acquisition_cost

        results = []

        for idx, row in group.iterrows():
            ltv_series = CustomerLifetimeValue.compute_ltv(
                premium=float(row['premium_mean']),
                loss_ratio=float(row['loss_ratio_mean']),
                expense_ratio=float(row['expense_ratio_mean']),
                retention_curve=retention_curve,
                discount_rate=discount_rate,
                acquisition_cost=float(row['acquisition_cost']),
            )
            results.append({
                **({segment_cols[0]: idx} if len(segment_cols) == 1 else dict(zip(segment_cols, idx))),
                'ltv_final': float(ltv_series.iloc[-1]),
                'ltv_series': ltv_series,
            })

        return pd.DataFrame(results)
