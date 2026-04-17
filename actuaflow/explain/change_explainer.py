"""
Change Explainer Module

Provides analysis utilities for comparing fitted GLM models (coefficients, diagnostics, premium impact).

Author: Michael Watson
License: MPL-2.0
"""

import logging
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import pandas as pd
from typing import Any

from actuaflow.glm.models import BaseGLM

logger = logging.getLogger(__name__)


def _safe_series(result):
    if result is None:
        return pd.Series(dtype=float)

    # Handle ModelResult from ActuaFlow BaseGLM
    if hasattr(result, 'coefficients'):
        return pd.Series(result.coefficients)

    # Handle statsmodels result object
    if hasattr(result, 'params'):
        return pd.Series(result.params)

    # Handle dictionary-like objects
    try:
        return pd.Series(dict(result))
    except Exception:
        return pd.Series(dtype=float)


def _get_diagnostic(model: BaseGLM) -> Dict[str, Optional[float]]:
    if not hasattr(model, 'fitted_') or not model.fitted_:
        return {
            'aic': None,
            'bic': None,
            'deviance': None,
            'dispersion': None,
            'n_obs': getattr(model, '_n_obs', None),
            'converged': None,
        }

    res = model.result_ if hasattr(model, 'result_') else None
    aic = getattr(res, 'aic', None) if res is not None else None
    bic = getattr(res, 'bic', None) if res is not None else None
    deviance = getattr(res, 'deviance', None) if res is not None else None
    dispersion = getattr(model, '_backend_result', None)
    if dispersion is not None and hasattr(dispersion, 'deviance'):
        dispersion = float(getattr(model._backend_result, 'pearson_chi2', np.nan) / model._backend_result.df_resid) if model._backend_result is not None else None
    else:
        dispersion = None

    return {
        'aic': aic,
        'bic': bic,
        'deviance': deviance,
        'dispersion': dispersion,
        'n_obs': getattr(model, '_n_obs', None),
        'converged': getattr(res, 'converged', None) if res is not None else None,
    }


class ChangeExplainer:
    """
    Compare two fitted models and summarize consequences.

    Parameters
    ----------
    model_a : BaseGLM
        Baseline model.
    model_b : BaseGLM
        Comparison model.
    labels : dict[str, str], optional
        Optional variable labels.
    """

    def __init__(self, model_a: BaseGLM, model_b: BaseGLM, labels: Optional[Dict[str, str]] = None):
        self.model_a = model_a
        self.model_b = model_b
        self.labels = labels or {}

    def coefficient_changes(self) -> pd.DataFrame:
        """coefficient_changes method.

        Returns
        -------
        pd.DataFrame
            Method return value.

        Raises
        ------
        ValueError, TypeError or RuntimeError on invalid input.
            Raised when an error condition occurs."""
        params_a = _safe_series(self.model_a.result_ if hasattr(self.model_a, 'result_') else None)
        params_b = _safe_series(self.model_b.result_ if hasattr(self.model_b, 'result_') else None)

        df = pd.DataFrame({'coef_a': params_a, 'coef_b': params_b})
        df = df.reset_index().rename(columns={'index': 'variable'})
        df['label'] = df['variable'].map(self.labels).fillna(df['variable'])

        if df.empty:
            df['abs_change'] = pd.Series(dtype=float)
            df['pct_change'] = pd.Series(dtype=float)
            df['relativity_a'] = pd.Series(dtype=float)
            df['relativity_b'] = pd.Series(dtype=float)
            df['relativity_pct_change'] = pd.Series(dtype=float)
            df['significant'] = pd.Series(dtype=bool)
            return df

        df['abs_change'] = (df['coef_b'] - df['coef_a']).abs()
        df['pct_change'] = (df['coef_b'] - df['coef_a']) / df['coef_a'].replace(0, np.nan) * 100

        # If no intercept is present, use the first term as baseline when available
        baseline_a = np.nan
        baseline_b = np.nan
        if df['variable'].dtype == object:
            intercept_a = df.loc[df['variable'].str.lower().isin(['intercept', 'const']), 'coef_a']
            intercept_b = df.loc[df['variable'].str.lower().isin(['intercept', 'const']), 'coef_b']
            if not intercept_a.empty:
                baseline_a = intercept_a.iloc[0]
            if not intercept_b.empty:
                baseline_b = intercept_b.iloc[0]

        if np.isnan(baseline_a) and not params_a.empty:
            baseline_a = params_a.iloc[0]
        if np.isnan(baseline_b) and not params_b.empty:
            baseline_b = params_b.iloc[0]

        def relativity(coef, baseline):
            """relativity method.

            Parameters
            ----------
            coef : Any
                Description of coef.
            baseline : Any
                Description of baseline.

            Returns
            -------
            Any
                Method return value.

            Raises
            ------
            ValueError, TypeError or RuntimeError on invalid input.
                Raised when an error condition occurs."""
            return np.nan if pd.isna(coef) or pd.isna(baseline) or baseline == 0 else coef / baseline

        df['relativity_a'] = df['coef_a'].apply(lambda c: relativity(c, baseline_a))
        df['relativity_b'] = df['coef_b'].apply(lambda c: relativity(c, baseline_b))
        df['relativity_pct_change'] = (df['relativity_b'] - df['relativity_a']) / df['relativity_a'].replace(0, np.nan) * 100
        df['significant'] = df['pct_change'].abs() > 5

        # Order by absolute relativity percentage change
        return df.sort_values(by='relativity_pct_change', key=lambda x: x.abs(), ascending=False).reset_index(drop=True)

    def diagnostic_changes(self) -> pd.DataFrame:
        """diagnostic_changes method.

        Returns
        -------
        pd.DataFrame
            Method return value.

        Raises
        ------
        ValueError, TypeError or RuntimeError on invalid input.
            Raised when an error condition occurs."""
        diag_a = _get_diagnostic(self.model_a)
        diag_b = _get_diagnostic(self.model_b)

        return pd.DataFrame([{
            'metric': 'aic',
            'model_a': diag_a['aic'],
            'model_b': diag_b['aic'],
        }, {
            'metric': 'bic',
            'model_a': diag_a['bic'],
            'model_b': diag_b['bic'],
        }, {
            'metric': 'deviance',
            'model_a': diag_a['deviance'],
            'model_b': diag_b['deviance'],
        }, {
            'metric': 'dispersion',
            'model_a': diag_a['dispersion'],
            'model_b': diag_b['dispersion'],
        }, {
            'metric': 'n_obs',
            'model_a': diag_a['n_obs'],
            'model_b': diag_b['n_obs'],
        }, {
            'metric': 'converged',
            'model_a': diag_a['converged'],
            'model_b': diag_b['converged'],
        }])

    def premium_impact(self, data: pd.DataFrame, exposure_col: Optional[str] = None) -> Dict[str, float]:
        """premium_impact method.

        Parameters
        ----------
        data : pd.DataFrame
            Description of data.
        exposure_col : Optional[str]
            Description of exposure_col.

        Returns
        -------
        Dict[str, float]
            Method return value.

        Raises
        ------
        ValueError, TypeError or RuntimeError on invalid input.
            Raised when an error condition occurs."""
        pred_a = self.model_a.predict(data)
        pred_b = self.model_b.predict(data)

        rel_change = pred_b / pred_a - 1
        rel_change = np.nan_to_num(rel_change, posinf=np.nan, neginf=np.nan)
        rel_change = np.where(np.isnan(rel_change), 0.0, rel_change)

        if exposure_col is not None and exposure_col in data:
            weights = data[exposure_col]
            if weights.sum() == 0:
                weights = None
            else:
                weights = weights / weights.sum()
        else:
            weights = None

        mean_pct_change = np.average(rel_change, weights=weights) if weights is not None else rel_change.mean()
        median_pct_change = np.median(rel_change)
        pct_increased = float((rel_change > 0.001).mean() * 100)
        pct_decreased = float((rel_change < -0.001).mean() * 100)
        pct_flat = float(100 - pct_increased - pct_decreased)

        exposure_weighted_change = np.average(rel_change, weights=weights) if weights is not None else mean_pct_change

        return {
            'mean_pct_change': float(mean_pct_change),
            'median_pct_change': float(median_pct_change),
            'pct_increased': float(pct_increased),
            'pct_decreased': float(pct_decreased),
            'pct_flat': float(pct_flat),
            'exposure_weighted_change': float(exposure_weighted_change),
        }

    def plain_english_summary(self) -> str:
        """plain_english_summary method.

        Returns
        -------
        str
            Method return value.

        Raises
        ------
        ValueError, TypeError or RuntimeError on invalid input.
            Raised when an error condition occurs."""
        d_a = _get_diagnostic(self.model_a)
        d_b = _get_diagnostic(self.model_b)

        instr = []
        family_a = getattr(self.model_a, 'family', 'unknown')
        family_b = getattr(self.model_b, 'family', 'unknown')
        if family_a != family_b:
            instr.append(f"Family changed from {family_a} to {family_b}.")

        aic_delta = None
        if d_a['aic'] is not None and d_b['aic'] is not None:
            aic_delta = d_b['aic'] - d_a['aic']
            instr.append(f"AIC delta: {aic_delta:.3f} (b - a).")

        coeff_changes = self.coefficient_changes()
        top3 = coeff_changes.head(3)
        if not top3.empty:
            phrases = []
            for _, r in top3.iterrows():
                phrases.append(f"{r['label']} {r['relativity_pct_change']:.1f}%")
            instr.append("Top 3 relativity changes: " + ", ".join(phrases) + ".")

        try:
            diagnostics = self.diagnostic_changes()
            aic_a = diagnostics.loc[diagnostics['metric'] == 'aic', 'model_a'].iloc[0]
            aic_b = diagnostics.loc[diagnostics['metric'] == 'aic', 'model_b'].iloc[0]
            if aic_a is not None and aic_b is not None:
                instr.append(f"Average AIC change: {aic_b - aic_a:.3f}.")
        except Exception:
            pass

        return " ".join(instr) if instr else "No meaningful changes detected."

    def plot_coefficient_changes(self, top_n: int = 15) -> Any:
        """plot_coefficient_changes method.

        Parameters
        ----------
        top_n : int
            Description of top_n.

        Returns
        -------
        Any
            Method return value.

        Raises
        ------
        ImportError
            Raised when an error condition occurs.
        ValueError
            Raised when an error condition occurs."""
        try:
            from matplotlib import pyplot as plt
            from matplotlib.figure import Figure
        except ImportError as e:
            raise ImportError("matplotlib is required for plot_coefficient_changes") from e

        df = self.coefficient_changes().copy()
        if df.empty:
            raise ValueError("No coefficients available to plot")

        df = df.head(top_n)
        labels = df['label']
        y = np.arange(len(labels))

        fig, ax = plt.subplots(figsize=(10, max(6, len(labels) * 0.5)))
        ax.barh(y - 0.2, df['relativity_a'], height=0.4, label='relativity_a')
        ax.barh(y + 0.2, df['relativity_b'], height=0.4, label='relativity_b')
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel('Relativity')
        ax.set_title('Coefficient Relativity Comparison')
        ax.legend()
        plt.tight_layout()
        return fig

    def plot_premium_distribution(self, data: pd.DataFrame) -> Any:
        """plot_premium_distribution method.

        Parameters
        ----------
        data : pd.DataFrame
            Description of data.

        Returns
        -------
        Any
            Method return value.

        Raises
        ------
        ImportError
            Raised when an error condition occurs."""
        try:
            from matplotlib import pyplot as plt
            from matplotlib.figure import Figure
        except ImportError as e:
            raise ImportError("matplotlib is required for plot_premium_distribution") from e

        pred_a = self.model_a.predict(data)
        pred_b = self.model_b.predict(data)

        diff = pred_b / pred_a - 1
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(diff, bins=40, color='tab:blue', alpha=0.7)
        ax.set_title('Premium Change Distribution (pred_b / pred_a - 1)')
        ax.set_xlabel('Relative Premium Change')
        ax.set_ylabel('Count')
        plt.tight_layout()
        return fig
