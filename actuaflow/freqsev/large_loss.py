"""
Large loss treatment for severity modeling.

Includes a parametric tail model (Generalized Pareto Distribution) for excess
losses above a threshold. Designed to support tail loading and threshold
summary for insurance severity analysis.

Author: Michael Watson
License: MPL-2.0
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genpareto

logger = logging.getLogger(__name__)


class LargeLossHandler:
    """Handler for high-severity claims using GPD tail modeling."""

    def __init__(self) -> None:
        self.threshold_: Optional[float] = None
        self.threshold_pct_: Optional[float] = None
        self.tail_dist_: Optional[genpareto] = None
        self.tail_alpha_: Optional[float] = None
        self.tail_scale_: Optional[float] = None
        self.large_loss_load_: Optional[float] = None
        self.n_observations_: Optional[int] = None
        self.n_excess_: Optional[int] = None
        self._fit_data: Optional[np.ndarray] = None

    def fit(
        self,
        claim_amounts: Any,
        threshold: Optional[float] = None,
        percentile: Optional[float] = None,
    ) -> "LargeLossHandler":
        """Fit a GPD tail model for claims above a threshold.

        Parameters
        ----------
        claim_amounts : array-like
            Claim amounts, includes positive values only.
        threshold : float, optional
            Fixed threshold value to mark large losses.
        percentile : float, optional
            Percentile for threshold (e.g. 0.95 for 95th percentile).

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If data is invalid or no exceedances are present.
        """
        arr = np.asarray(claim_amounts).astype(float).flatten()

        if arr.size == 0:
            raise ValueError("claim_amounts is empty")

        # Keep only finite positive claims
        arr = arr[np.isfinite(arr)]
        arr = arr[arr > 0]

        if arr.size == 0:
            raise ValueError("claim_amounts must contain positive values")

        # Determine threshold
        if threshold is not None and percentile is not None:
            raise ValueError("Provide one of threshold or percentile, not both")

        if percentile is not None:
            if not (0 < percentile < 1):
                raise ValueError("percentile must be between 0 and 1")
            self.threshold_pct_ = float(percentile)
            self.threshold_ = float(np.quantile(arr, percentile))
        elif threshold is not None:
            if threshold <= 0:
                raise ValueError("threshold must be positive")
            self.threshold_ = float(threshold)
            self.threshold_pct_ = float((arr <= threshold).sum() / arr.size)
        else:
            # default 95th percentile
            self.threshold_pct_ = 0.95
            self.threshold_ = float(np.quantile(arr, self.threshold_pct_))

        # Excesses relative to threshold
        exceedances = arr[arr > self.threshold_] - self.threshold_
        self.n_observations_ = int(arr.size)
        self.n_excess_ = int(exceedances.size)

        if self.n_excess_ == 0:
            raise ValueError("No exceedances above threshold for GPD fitting")

        # Fit GPD to excesses (location fixed to 0)
        c, loc, scale = genpareto.fit(exceedances, floc=0)

        self.tail_alpha_ = float(c)
        self.tail_scale_ = float(scale)
        self.tail_dist_ = genpareto(c, loc=0, scale=scale)

        # Expected tail excess amount per claim
        if self.tail_alpha_ >= 1:
            expected_excess = np.inf
        else:
            expected_excess = self.tail_scale_ / (1 - self.tail_alpha_)

        # Probability of tail exceedance
        p_exceed = 1.0 - float((arr <= self.threshold_).sum() / arr.size)

        # Load as proportion of mean claim size coming from tail
        mean_claim = float(arr.mean()) if arr.mean() > 0 else np.nan
        self.large_loss_load_ = float(
            (p_exceed * expected_excess) / mean_claim
            if mean_claim > 0 and np.isfinite(expected_excess)
            else np.inf
        )

        self._fit_data = arr

        logger.info(
            "LargeLossHandler fitted: threshold=%.2f, pct=%.4f, tail_alpha=%.4f, "
            "tail_scale=%.4f, large_loss_load=%.6f",
            self.threshold_, self.threshold_pct_, self.tail_alpha_, self.tail_scale_, self.large_loss_load_
        )

        return self

    def apply(self, claim_amounts: Any) -> pd.DataFrame:
        """Apply large loss capping/excess tagging to claim amounts."""
        if self.threshold_ is None:
            raise ValueError("Model must be fitted before calling apply()")

        arr = np.asarray(claim_amounts).astype(float).flatten()
        capped = np.minimum(arr, self.threshold_)
        excess = np.maximum(arr - self.threshold_, 0.0)
        large_loss_flag = excess > 0.0

        df = pd.DataFrame({
            'original': arr,
            'capped': capped,
            'excess': excess,
            'large_loss_flag': large_loss_flag.astype(int),
        })

        return df

    def implied_load(self, target_pct: float = 0.999) -> float:
        """Compute implied upper-tail quantile loading relative to threshold."""
        if self.tail_dist_ is None or self.threshold_pct_ is None:
            raise ValueError("Model must be fitted before calling implied_load()")

        if not (0 < target_pct < 1):
            raise ValueError("target_pct must be between 0 and 1")

        # If the target quantile is below threshold, implied load is 0
        if target_pct <= self.threshold_pct_:
            return 0.0

        # Tail probability inside GPD part
        tail_prob = (target_pct - self.threshold_pct_) / (1.0 - self.threshold_pct_)
        tail_prob = float(np.clip(tail_prob, 0.0, 0.999999))

        excess_quantile = self.tail_dist_.ppf(tail_prob)
        quantile_value = self.threshold_ + excess_quantile

        if self.threshold_ <= 0:
            raise ValueError("threshold must be positive for implied_load computation")

        return float(quantile_value / self.threshold_)

    def summary(self) -> Dict[str, Any]:
        """Return key statistics from large loss tail model."""
        if self.threshold_ is None:
            raise ValueError("Model must be fitted before calling summary()")

        return {
            'threshold': self.threshold_,
            'threshold_pct': self.threshold_pct_,
            'n_observations': self.n_observations_,
            'n_excess': self.n_excess_,
            'tail_alpha': self.tail_alpha_,
            'tail_scale': self.tail_scale_,
            'large_loss_load': self.large_loss_load_,
        }

    def plot_severity_distribution(self):
        """Plot claim distribution with tail fit overlay."""
        if self._fit_data is None or self.tail_dist_ is None:
            raise ValueError("Model must be fitted before plotting")

        fig, ax = plt.subplots(figsize=(9, 6))

        ax.hist(
            self._fit_data,
            bins=50,
            density=True,
            alpha=0.4,
            color='steelblue',
            label='Empirical severity',
            edgecolor='black',
            linewidth=0.2,
        )

        # GPD tail overlay (scaled to empirical portion)
        x_tail = np.linspace(self.threshold_, np.percentile(self._fit_data, 99.9) * 1.2, 200)
        tail_excess = x_tail - self.threshold_
        tail_pdf = (1.0 - self.threshold_pct_) * self.tail_dist_.pdf(tail_excess)

        ax.plot(x_tail, tail_pdf, color='darkred', linewidth=2.0, label='GPD tail fit')

        ax.axvline(self.threshold_, color='black', linestyle='--', label='Threshold')
        ax.set_title('Severity with Large Loss Tail Fit')
        ax.set_xlabel('Claim Amount')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)

        return fig
