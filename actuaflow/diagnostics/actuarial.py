"""Actuarial model diagnostics and validation utilities.

Author: Michael Watson
License: MPL-2.0
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _safe_divide(num: Union[float, np.ndarray, pd.Series],
                 denom: Union[float, np.ndarray, pd.Series]) -> Union[float, np.ndarray, pd.Series]:
    """Safely divide without raising on divide-by-zero."""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.divide(num, denom)
    if isinstance(result, np.ndarray):
        result = np.nan_to_num(result, nan=np.nan, posinf=np.nan, neginf=np.nan)
    elif isinstance(result, pd.Series):
        result = result.replace([np.inf, -np.inf], np.nan)
    return result


def actual_vs_expected(
    model: Any,
    data: pd.DataFrame,
    actual_col: str,
    segment_cols: Optional[Union[str, List[str]]] = None,
    exposure_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare observed and expected values by segment and overall.

    Parameters
    ----------
    model : object
        Object with .predict(data) returning expected values.
    data : pd.DataFrame
        Observed dataset including actual values and optional exposure.
    actual_col : str
        Column name with observed target values.
    segment_cols : str or list of str, optional
        Column(s) for segmentation.
    exposure_col : str, optional
        Exposure column name. If provided, expected values are scaled by exposure.

    Returns
    -------
    dict
        Contains detail DataFrame, overall summary and segmented summary.
    """
    if actual_col not in data.columns:
        raise ValueError(f"actual_col '{actual_col}' is not in data")

    if segment_cols is None:
        segment_cols_list: List[str] = []
    elif isinstance(segment_cols, str):
        segment_cols_list = [segment_cols]
    else:
        segment_cols_list = list(segment_cols)

    # Ensure model has predict support
    if not hasattr(model, 'predict'):
        raise AttributeError("Model must implement predict(data)")

    expected_raw = model.predict(data)
    expected = pd.Series(np.asarray(expected_raw, dtype=float), index=data.index, name='expected')

    if exposure_col is not None:
        if exposure_col not in data.columns:
            raise ValueError(f"exposure_col '{exposure_col}' is not in data")
        expected = expected * data[exposure_col]

    df = data.copy()
    df['expected'] = expected
    df['actual'] = df[actual_col]
    df['residual'] = df['actual'] - df['expected']
    df['ratio'] = _safe_divide(df['actual'], df['expected'])

    overall_actual = float(df['actual'].sum())
    overall_expected = float(df['expected'].sum())
    overall_ratio = float(_safe_divide(overall_actual, overall_expected))

    result: Dict[str, Any] = {
        'detail': df,
        'overall': {
            'actual': overall_actual,
            'expected': overall_expected,
            'ratio': overall_ratio,
            'n': int(len(df))
        }
    }

    if segment_cols_list:
        missing = [c for c in segment_cols_list if c not in df.columns]
        if missing:
            raise ValueError(f"segment_cols missing in data: {missing}")

        grouped = df.groupby(segment_cols_list).agg(
            actual=('actual', 'sum'),
            expected=('expected', 'sum'),
            count=(actual_col, 'size')
        ).reset_index()
        grouped['ratio'] = _safe_divide(grouped['actual'], grouped['expected'])
        result['segments'] = grouped

    return result


def double_lift_chart(
    model_a: Any,
    model_b: Any,
    data: pd.DataFrame,
    actual_col: str,
    n_deciles: int = 10,
) -> pd.DataFrame:
    """Compute a double lift table comparing two models.

    Parameters
    ----------
    model_a : object
        First model with .predict(data).
    model_b : object
        Second model with .predict(data).
    data : pd.DataFrame
        Validation data.
    actual_col : str
        Actual target column name.
    n_deciles : int
        Number of buckets for lift chart.

    Returns
    -------
    pd.DataFrame
        Lift table with bin-level actual/predicted comparisons.
    """
    if actual_col not in data.columns:
        raise ValueError(f"actual_col '{actual_col}' is not in data")

    if not hasattr(model_a, 'predict') or not hasattr(model_b, 'predict'):
        raise AttributeError("Both models must implement predict(data)")

    y_true = data[actual_col].astype(float)
    p_a = pd.Series(model_a.predict(data), index=data.index, dtype=float)
    p_b = pd.Series(model_b.predict(data), index=data.index, dtype=float)

    df = pd.DataFrame({
        'actual': y_true,
        'pred_a': p_a,
        'pred_b': p_b,
    })

    # Sort by predicted mixture to avoid ties in one model
    df['score'] = (df['pred_a'] + df['pred_b']) / 2.0
    df = df.sort_values('score', ascending=False).reset_index(drop=True)
    df['decile'] = pd.qcut(df.index, q=n_deciles, labels=False, duplicates='drop')

    grouped = df.groupby('decile').agg(
        n_obs=('actual', 'size'),
        actual_mean=('actual', 'mean'),
        pred_a_mean=('pred_a', 'mean'),
        pred_b_mean=('pred_b', 'mean')
    ).reset_index()

    overall_actual = df['actual'].mean()
    grouped['actual_lift'] = _safe_divide(grouped['actual_mean'], overall_actual)
    grouped['pred_a_lift'] = _safe_divide(grouped['pred_a_mean'], df['pred_a'].mean())
    grouped['pred_b_lift'] = _safe_divide(grouped['pred_b_mean'], df['pred_b'].mean())
    grouped['ratio_a'] = _safe_divide(grouped['actual_mean'], grouped['pred_a_mean'])
    grouped['ratio_b'] = _safe_divide(grouped['actual_mean'], grouped['pred_b_mean'])

    return grouped


def minimum_bias_check(
    model: Any,
    data: pd.DataFrame,
    actual_col: str,
    factor_cols: Union[str, List[str]]
) -> Dict[str, pd.DataFrame]:
    """Calculate bias by factor levels (actual / expected)."""
    if actual_col not in data.columns:
        raise ValueError(f"actual_col '{actual_col}' is not in data")

    if isinstance(factor_cols, str):
        factor_cols = [factor_cols]

    missing = [c for c in factor_cols if c not in data.columns]
    if missing:
        raise ValueError(f"Missing factor columns: {missing}")

    if not hasattr(model, 'predict'):
        raise AttributeError("Model must implement predict(data)")

    expected = pd.Series(model.predict(data), index=data.index, dtype=float)
    observed = data[actual_col].astype(float)
    df = data.copy()
    df['_expected_'] = expected
    df['_actual_'] = observed

    bias_table: Dict[str, pd.DataFrame] = {}
    for factor in factor_cols:
        group = df.groupby(factor).agg(
            actual=('_actual_', 'sum'),
            expected=('_expected_', 'sum'),
            count=(actual_col, 'size'),
        ).reset_index()
        group['bias'] = _safe_divide(group['actual'], group['expected'])
        bias_table[factor] = group

    return bias_table


def claim_count_distribution(
    model: Any,
    data: pd.DataFrame,
    count_col: str
) -> Dict[str, Any]:
    """Validate claim count distribution and compare model expectation."""
    if count_col not in data.columns:
        raise ValueError(f"count_col '{count_col}' is not in data")

    if not hasattr(model, 'predict'):
        raise AttributeError("Model must implement predict(data)")

    actual_count = data[count_col].astype(int).value_counts().sort_index()

    expected = pd.Series(model.predict(data), index=data.index, dtype=float)
    expected_rounded = expected.round().clip(lower=0).astype(int)
    expected_count = expected_rounded.value_counts().sort_index()

    max_count = max(actual_count.index.max(), expected_count.index.max())
    idx = pd.Index(range(max_count + 1), name='claim_count')

    dist = pd.DataFrame({
        'actual': actual_count.reindex(idx, fill_value=0),
        'predicted': expected_count.reindex(idx, fill_value=0)
    }).reset_index()

    summary = {
        'mean_actual': float(actual_count.index.to_series().dot(actual_count) / actual_count.sum()),
        'mean_predicted': float(expected_rounded.value_counts().sort_index().index.to_series().dot(expected_rounded.value_counts().sort_index()) / expected_rounded.count()),
        'n_obs': int(len(data))
    }

    return {'distribution': dist, 'summary': summary}


def loss_ratio_validation(
    model: Any,
    data: pd.DataFrame,
    premium_col: str,
    actual_loss_col: str,
    target_lr: Optional[float] = None,
    tolerance: float = 0.2,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Validate loss ratios against model predictions.

    Parameters
    ----------
    model : object
        Model with .predict(data).
    data : pd.DataFrame
        Data containing premium and actual loss columns.
    premium_col : str
        Column name for earned/earned premium.
    actual_loss_col : str
        Column name for observed losses.
    target_lr : float, optional
        Optional target loss ratio for comparison.
    tolerance : float
        Tolerance for violation flagging (relative difference).

    Returns
    -------
    dict
        Summary and row-level LR information.
    """
    if premium_col not in data.columns:
        raise ValueError(f"premium_col '{premium_col}' is not in data")
    if actual_loss_col not in data.columns:
        raise ValueError(f"actual_loss_col '{actual_loss_col}' is not in data")

    if not hasattr(model, 'predict'):
        raise AttributeError("Model must implement predict(data)")

    premium = data[premium_col].astype(float)
    actual_loss = data[actual_loss_col].astype(float)
    predicted_loss = pd.Series(model.predict(data), index=data.index, dtype=float)

    observed_lr = _safe_divide(actual_loss, premium)
    predicted_lr = _safe_divide(predicted_loss, premium)

    df = data.copy()
    df['observed_loss_ratio'] = observed_lr
    df['predicted_loss_ratio'] = predicted_lr
    df['lr_diff'] = df['observed_loss_ratio'] - df['predicted_loss_ratio']
    df['lr_diff_pct'] = _safe_divide(df['lr_diff'], df['predicted_loss_ratio'])

    summary = {
        'observed_lr': float(np.nanmean(observed_lr)),
        'predicted_lr': float(np.nanmean(predicted_lr)),
        'bias': float(_safe_divide(np.nanmean(observed_lr), np.nanmean(predicted_lr))),
        'nonconforming': int((np.abs(df['lr_diff_pct']) > tolerance).sum())
    }

    if target_lr is not None and target_lr > 0:
        summary['target_lr'] = target_lr
        summary['target_diff'] = float(_safe_divide(summary['observed_lr'] - target_lr, target_lr))

    return {
        'detail': df,
        'summary': summary,
    }


def coefficient_stability(
    model: Any,
    data: pd.DataFrame,
    date_col: str,
    n_splits: int = 3
) -> Dict[str, Any]:
    """Calculate coefficient stability from split time windows.

    The function splits data by date_col into n_splits and refits the model
    on each time segment (when possible) to compare parameter drift.
    """
    if date_col not in data.columns:
        raise ValueError(f"date_col '{date_col}' is not in data")

    if not hasattr(model, 'predict'):
        raise AttributeError("Model must implement predict(data)")

    if not hasattr(model, 'fit') or not hasattr(model, '_formula'):
        raise AttributeError("Model must support .fit and have _formula for stability check")

    # Convert date to datetime for split
    date_series = pd.to_datetime(data[date_col])

    # Bins by quantile edges
    data_with_date = data.copy()
    data_with_date['_bin'] = pd.qcut(date_series.rank(method='first'), q=n_splits, labels=False, duplicates='drop')

    coefficients: Dict[str, Dict[str, float]] = {}
    for bin_idx in sorted(data_with_date['_bin'].unique()):
        subset = data_with_date[data_with_date['_bin'] == bin_idx]
        if subset.shape[0] < 3:
            coefficients[f'bin_{bin_idx}'] = {}
            continue

        model_copy = deepcopy(model)
        try:
            model_copy.fit(subset, model._formula, offset=getattr(model, '_offset_column', None))
            coefs = getattr(model_copy, 'coefficients_', {})
            coefficients[f'bin_{bin_idx}'] = coefs
        except Exception:
            coefficients[f'bin_{bin_idx}'] = {}

    # Build parameter stability output
    coef_df = pd.DataFrame.from_dict(coefficients, orient='index')
    coef_df.index.name = 'bin'
    coef_df = coef_df.astype(float)

    # Compute pairwise range for each coefficient
    param_cols = coef_df.columns.tolist()
    stable_df = pd.DataFrame(index=param_cols, columns=['min', 'max', 'range', 'std'])

    for param in param_cols:
        values = [coef_df.loc[b].get(param, np.nan) if isinstance(coef_df.loc[b], dict) else np.nan for b in coef_df.index]
        values_arr = np.array([v for v in values if v is not None and not pd.isna(v)], dtype=float)
        if values_arr.size > 0:
            stable_df.loc[param, 'min'] = float(np.nanmin(values_arr))
            stable_df.loc[param, 'max'] = float(np.nanmax(values_arr))
            stable_df.loc[param, 'range'] = float(np.nanmax(values_arr) - np.nanmin(values_arr))
            stable_df.loc[param, 'std'] = float(np.nanstd(values_arr))
        else:
            stable_df.loc[param, ['min', 'max', 'range', 'std']] = np.nan

    return {
        'coefficient_splits': coef_df,
        'stability': stable_df,
    }


class ActuarialDiagnostics:
    """Composite wrapper for running multiple actuarial diagnostic checks."""

    def __init__(
        self,
        model: Any,
        data: pd.DataFrame,
        actual_col: str,
        segment_cols: Optional[Union[str, List[str]]] = None,
        exposure_col: Optional[str] = None,
        premium_col: Optional[str] = None,
        target_lr: float = 0.65,
    ) -> None:
        self.model = model
        self.data = data
        self.actual_col = actual_col
        self.segment_cols = segment_cols
        self.exposure_col = exposure_col
        self.premium_col = premium_col
        self.target_lr = target_lr
        self.results: Dict[str, Any] = {}

    def run_all(self) -> Dict[str, Any]:
        """Execute all supported diagnostics and return results dict."""
        self.results = {}

        self.results['actual_vs_expected'] = actual_vs_expected(
            model=self.model,
            data=self.data,
            actual_col=self.actual_col,
            segment_cols=self.segment_cols,
            exposure_col=self.exposure_col,
        )

        # In modeling workflow, claim_count_distribution and minimum_bias_check rely on actual_col
        self.results['minimum_bias_check'] = minimum_bias_check(
            model=self.model,
            data=self.data,
            actual_col=self.actual_col,
            factor_cols=self.segment_cols or [],
        )

        self.results['claim_count_distribution'] = claim_count_distribution(
            model=self.model,
            data=self.data,
            count_col=self.actual_col,
        )

        if self.premium_col is not None:
            self.results['loss_ratio_validation'] = loss_ratio_validation(
                model=self.model,
                data=self.data,
                premium_col=self.premium_col,
                actual_loss_col=self.actual_col,
                target_lr=self.target_lr,
            )

        if 'date' in self.data.columns:
            self.results['coefficient_stability'] = coefficient_stability(
                model=self.model,
                data=self.data,
                date_col='date',
                n_splits=3,
            )

        return self.results

    def report(self) -> str:
        """Render a human-readable text report of the diagnostics."""
        if not self.results:
            raise ValueError("No diagnostics results available; call run_all() first")

        lines = ["Actuarial Diagnostics Report", "===========================\n"]

        overall = self.results.get('actual_vs_expected', {}).get('overall', {})
        if overall:
            lines.append(f"N: {overall.get('n', 'na')}")
            lines.append(f"Actual/Expected Ratio: {overall.get('ratio', np.nan):.4f}")
            lines.append(f"Actual Total: {overall.get('actual', np.nan):.2f}")
            lines.append(f"Expected Total: {overall.get('expected', np.nan):.2f}\n")

        if 'loss_ratio_validation' in self.results:
            lr_summary = self.results['loss_ratio_validation']['summary']
            lines.append("Loss Ratio validation:")
            lines.append(f"  Observed LR: {lr_summary.get('observed_lr', np.nan):.4f}")
            lines.append(f"  Predicted LR: {lr_summary.get('predicted_lr', np.nan):.4f}")
            lines.append(f"  Nonconforming rows: {lr_summary.get('nonconforming', 0)}\n")

        if 'coefficient_stability' in self.results:
            stability = self.results['coefficient_stability']['stability']
            if not stability.empty:
                lines.append("Coefficient Stability Summary:")
                for param, row in stability.iterrows():
                    lines.append(
                        f"  {param}: range={row.get('range', np.nan):.6f}, std={row.get('std', np.nan):.6f}"
                    )

        return "\n".join(lines)
