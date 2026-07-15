"""
Frequency-Severity Copula Dependence Modeling

Provides a simple copula-based dependence wrapper for frequency and severity
observations. This is useful when frequency and severity are not independent and
joint sampling is required for aggregate loss simulation.

Author: ActuaFlow
License: MPL-2.0
"""

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

logger = logging.getLogger(__name__)


class FrequencySeverityCopula:
    """
    Joint frequency-severity copula model.

    Parameters
    ----------
    copula_type : str, default='gaussian'
        Type of copula to use. Supported values: 'gaussian', 'independence'.
    freq_model : object, optional
        Optional fitted frequency model that supports predict(). If provided,
        its fitted predictions are used to define the frequency marginal.
    sev_model : object, optional
        Optional fitted severity model that supports predict(). If provided,
        its fitted predictions are used to define the severity marginal.
    """

    def __init__(
        self,
        copula_type: str = 'gaussian',
        freq_model: Optional[Any] = None,
        sev_model: Optional[Any] = None,
    ) -> None:
        valid_types = {'gaussian', 'independence'}
        if copula_type not in valid_types:
            raise ValueError(
                f"Unsupported copula_type '{copula_type}'. "
                f"Valid values: {sorted(valid_types)}"
            )

        self.copula_type = copula_type
        self.freq_model = freq_model
        self.sev_model = sev_model

        self.fitted_: bool = False
        self.rho_: Optional[float] = None
        self.tail_rho_: Optional[float] = None
        self.independence_pvalue_: Optional[float] = None
        self.alert_: Optional[str] = None
        self._data: Optional[pd.DataFrame] = None
        self._freq_col: Optional[str] = None
        self._sev_col: Optional[str] = None
        self._weight_col: Optional[str] = None
        self._copula_rho: float = 0.0

    def _validate_data(
        self,
        data: pd.DataFrame,
        freq_col: str,
        sev_col: str,
        weight_col: Optional[str],
    ) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")

        if len(data) == 0:
            raise ValueError("data must not be empty")

        for column in (freq_col, sev_col):
            if column not in data.columns:
                raise ValueError(f"Column '{column}' not found in data")
            if data[column].isnull().any():
                raise ValueError(f"Column '{column}' contains missing values")

        if weight_col is not None:
            if weight_col not in data.columns:
                raise ValueError(f"Weight column '{weight_col}' not found in data")
            if (data[weight_col] <= 0).any():
                raise ValueError("Weights must be positive")

    @staticmethod
    def _rank_to_uniform(values: pd.Series) -> np.ndarray:
        ranks = values.rank(method='average')
        n = len(values)
        return (ranks / (n + 1)).to_numpy(dtype=float)

    @staticmethod
    def _spearman_to_gaussian_rho(spearman_rho: float) -> float:
        return float(np.clip(2.0 * np.sin(np.pi * spearman_rho / 6.0), -0.9999, 0.9999))

    @staticmethod
    def _estimate_tail_dependence(u: np.ndarray, v: np.ndarray, quantile: float = 0.95) -> float:
        if len(u) == 0 or len(v) == 0:
            return 0.0

        lower_prob = np.mean((u < 1.0 - quantile) & (v < 1.0 - quantile))
        upper_prob = np.mean((u > quantile) & (v > quantile))

        lower_rho = float(lower_prob / (1.0 - quantile)) if quantile < 1.0 else 0.0
        upper_rho = float(upper_prob / (1.0 - quantile)) if quantile < 1.0 else 0.0

        return float((lower_rho + upper_rho) / 2.0)

    @staticmethod
    def _weighted_cdf(values: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
        order = np.argsort(values)
        sorted_values = values[order]
        if weights is None:
            cdf = np.arange(1, len(values) + 1, dtype=float) / len(values)
            return sorted_values, cdf

        weights = np.asarray(weights, dtype=float)
        if len(weights) != len(values):
            raise ValueError("weights must have the same length as values")

        sorted_weights = weights[order]
        cdf = np.cumsum(sorted_weights)
        total = float(cdf[-1])
        if total <= 0:
            raise ValueError("Sum of weights must be positive")
        return sorted_values, cdf / total

    @staticmethod
    def _inverse_empirical_cdf(
        u: np.ndarray,
        values: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if len(values) == 0:
            return np.zeros_like(u, dtype=float)

        sorted_values, cdf = FrequencySeverityCopula._weighted_cdf(values, weights)
        cdf = np.concatenate(([0.0], cdf))
        sorted_values = np.concatenate(([sorted_values[0]], sorted_values))
        return np.interp(u, cdf, sorted_values).astype(float)

    def _build_alert(self) -> str:
        if self.independence_pvalue_ is None or self.rho_ is None:
            return "Dependence has not been computed"

        if self.independence_pvalue_ > 0.05 or abs(self.rho_) < 0.1:
            return (
                "No strong evidence of frequency-severity dependence. "
                "Joint behavior is consistent with independence."
            )
        if abs(self.rho_) < 0.35:
            return "Weak dependence detected between frequency and severity."
        if abs(self.rho_) < 0.65:
            return "Moderate dependence detected between frequency and severity."
        return "Strong dependence detected between frequency and severity."

    def _select_marginal_values(self, column: str) -> np.ndarray:
        if column == self._freq_col and self.freq_model is not None:
            try:
                return np.asarray(self.freq_model.predict(self._data), dtype=float)
            except Exception:
                pass

        if column == self._sev_col and self.sev_model is not None:
            try:
                return np.asarray(self.sev_model.predict(self._data), dtype=float)
            except Exception:
                pass

        return np.asarray(self._data[column].astype(float).to_numpy(), dtype=float)

    def _simulate_copula(
        self,
        n_sim: int,
        random_state: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(random_state)

        if self.copula_type == 'independence':
            return rng.random(n_sim), rng.random(n_sim)

        z = rng.standard_normal((n_sim, 2))
        rho = self._copula_rho
        if rho == 0.0:
            return norm.cdf(z[:, 0]), norm.cdf(z[:, 1])

        cov = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
        z = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=n_sim)
        return norm.cdf(z[:, 0]), norm.cdf(z[:, 1])

    def fit(
        self,
        data: pd.DataFrame,
        freq_col: str,
        sev_col: str,
        weight_col: Optional[str] = None,
    ) -> "FrequencySeverityCopula":
        self._validate_data(data, freq_col, sev_col, weight_col)

        self._data = data.copy()
        self._freq_col = freq_col
        self._sev_col = sev_col
        self._weight_col = weight_col

        frequency = self._data[self._freq_col].astype(float)
        severity = self._data[self._sev_col].astype(float)

        result = spearmanr(frequency, severity)
        self.rho_ = float(result.correlation) if result.correlation is not None and not np.isnan(result.correlation) else 0.0
        self.independence_pvalue_ = float(result.pvalue) if result.pvalue is not None and not np.isnan(result.pvalue) else 1.0

        u = self._rank_to_uniform(self._data[self._freq_col])
        v = self._rank_to_uniform(self._data[self._sev_col])
        self.tail_rho_ = self._estimate_tail_dependence(u, v)

        if self.copula_type == 'gaussian':
            self._copula_rho = self._spearman_to_gaussian_rho(self.rho_)
        else:
            self._copula_rho = 0.0

        self.alert_ = self._build_alert()
        self.fitted_ = True
        return self

    def simulate(
        self,
        n_sim: int = 10000,
        random_state: Optional[int] = None,
    ) -> pd.DataFrame:
        if not self.fitted_:
            raise ValueError("Copula must be fitted before simulation")

        n_sim = int(n_sim)
        if n_sim <= 0:
            raise ValueError("n_sim must be a positive integer")

        u, v = self._simulate_copula(n_sim=n_sim, random_state=random_state)
        freq_values = self._select_marginal_values(self._freq_col)
        sev_values = self._select_marginal_values(self._sev_col)

        freq_sim = self._inverse_empirical_cdf(u, freq_values)
        sev_sim = self._inverse_empirical_cdf(v, sev_values)
        freq_sim = np.maximum(0.0, np.rint(freq_sim))

        aggregate = freq_sim * sev_sim
        return pd.DataFrame(
            {
                'frequency': freq_sim,
                'severity': sev_sim,
                'aggregate': aggregate,
            }
        )

    def dependence_summary(self) -> Dict[str, Any]:
        if not self.fitted_:
            raise ValueError("Copula must be fitted before requesting a summary")

        return {
            'copula_type': self.copula_type,
            'n_obs': len(self._data) if self._data is not None else 0,
            'spearman_rho': float(self.rho_) if self.rho_ is not None else 0.0,
            'tail_rho': float(self.tail_rho_) if self.tail_rho_ is not None else 0.0,
            'independence_pvalue': float(self.independence_pvalue_) if self.independence_pvalue_ is not None else 1.0,
            'alert': self.alert_ or "Dependence summary available",
        }

    def expected_aggregate(
        self,
        n_policies: int = 1,
        n_sim: int = 10000,
        random_state: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not self.fitted_:
            raise ValueError("Copula must be fitted before computing expected aggregate")

        if n_policies <= 0:
            raise ValueError("n_policies must be a positive integer")

        simulated = self.simulate(n_sim=n_sim, random_state=random_state)
        expected_freq = float(simulated['frequency'].mean())
        expected_sev = float(simulated['severity'].mean())
        expected_agg = float(simulated['aggregate'].mean())

        return {
            'n_policies': int(n_policies),
            'expected_frequency_per_policy': expected_freq,
            'expected_severity_per_policy': expected_sev,
            'expected_aggregate_per_policy': expected_agg,
            'expected_aggregate_total': expected_agg * n_policies,
            'copula_type': self.copula_type,
            'spearman_rho': float(self.rho_) if self.rho_ is not None else 0.0,
            'tail_rho': float(self.tail_rho_) if self.tail_rho_ is not None else 0.0,
        }
