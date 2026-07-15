"""Quantile premium principle support for frequency-severity pricing.

This module provides classes to fit frequency models, adjust severity
predictions using quantile regression, and price policies using the
Quantile Premium Principle (QPP).

Author: Michael Watson
License: MPL-2.0
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from actuaflow.exceptions import (
    InvalidDataTypeError,
    InvalidValueError,
    ModelNotFittedError,
)
from actuaflow.glm.models import FrequencyGLM
from actuaflow.glm.quantile_regression import QuantileGLM

logger = logging.getLogger(__name__)


class FrequencyModel:
    """Lightweight frequency wrapper used by QPP workflows.

    The frequency model is used in QPP to estimate the zero-claim
    probability for each policy, which drives the policy-specific
    severity quantile adjustment.
    """

    def __init__(self, family: str = "poisson", link: str = "log") -> None:
        self.family = family
        self.link = link
        self.model_: Optional[FrequencyGLM] = None

    def fit(
        self,
        formula: str,
        data: pd.DataFrame,
        offset: Optional[str] = None,
        weights: Optional[str] = None,
    ) -> "FrequencyModel":
        if not isinstance(data, pd.DataFrame):
            raise InvalidDataTypeError("data must be a pandas DataFrame")

        self.model_ = FrequencyGLM(family=self.family, link=self.link)
        self.model_.fit(data, formula, offset=offset, weights=weights)
        return self

    def predict(self, newdata: Optional[pd.DataFrame] = None) -> np.ndarray:
        if self.model_ is None or not getattr(self.model_, 'fitted_', False):
            raise ModelNotFittedError()
        return self.model_.predict(newdata)

    def predict_zero_probability(self, newdata: Optional[pd.DataFrame] = None) -> np.ndarray:
        """Return the policy-specific zero-claim probability from the frequency model."""
        if self.model_ is None or not getattr(self.model_, 'fitted_', False):
            raise ModelNotFittedError()

        mu = np.asarray(self.model_.predict(newdata), dtype=float)
        if self.family.lower() == "poisson":
            return np.exp(-mu)

        backend = getattr(self.model_, '_backend_result', None)
        if backend is None:
            raise ModelNotFittedError()

        family = getattr(getattr(backend, 'model', None), 'family', None)
        alpha = getattr(family, 'alpha', None)
        if alpha is None:
            raise InvalidValueError(
                column="frequency_model",
                constraint=(
                    "Zero-claim probability for negative binomial requires a "
                    "dispersion parameter available in the fitted model"
                ),
            )

        return np.power(1.0 + alpha * mu, -1.0 / alpha)

    def is_fitted(self) -> bool:
        return self.model_ is not None and getattr(self.model_, 'fitted_', False)


class QPPAdjuster:
    """Adjust severity predictions using per-policy τᵢ quantiles.

    QPP uses frequency-model-derived zero-claim probabilities to compute
    policy-specific severity quantiles. This class is a thin wrapper around
    the severity quantile model and enforces that the quantile vector comes
    from the frequency model rather than a fixed or user-defined function.
    """

    def __init__(
        self,
        severity_model: QuantileGLM,
    ) -> None:
        self.severity_model = severity_model

    def predict_adjusted_severity(
        self,
        newdata: pd.DataFrame,
        quantiles: Sequence[float],
    ) -> np.ndarray:
        if not isinstance(newdata, pd.DataFrame):
            raise InvalidDataTypeError("newdata must be a pandas DataFrame")

        quantile_array = np.asarray(quantiles, dtype=float)
        if quantile_array.ndim != 1 or quantile_array.size not in (1, len(newdata)):
            raise InvalidValueError(
                column="quantiles",
                constraint="quantiles must be a scalar or sequence with length equal to newdata rows",
            )
        if np.any((quantile_array < 0.0) | (quantile_array > 1.0)):
            raise InvalidValueError(
                column="quantiles",
                constraint="Quantile values must be between 0 and 1",
            )
        if quantile_array.size == 1:
            quantile_array = np.full(len(newdata), quantile_array.item(), dtype=float)

        if not self.severity_model.fitted_:
            raise ModelNotFittedError("Severity quantile model must be fitted before prediction")

        return self.severity_model.predict_at_quantiles(newdata, quantile_array)


class QPPPricer:
    """Price policies using the Quantile Premium Principle (QPP).

    QPP prices each policy using the τᵢ-quantile of the conditional severity
    distribution rather than the expected loss. The policy-specific quantile
    τᵢ is derived from the frequency model's zero-claim probability.
    """

    def __init__(
        self,
        frequency_model: FrequencyModel,
        severity_adjuster: QPPAdjuster,
        base_quantile: float = 0.95,
    ) -> None:
        self.frequency_model = frequency_model
        self.severity_adjuster = severity_adjuster
        self.base_quantile = float(base_quantile)

    def _compute_tau(self, newdata: pd.DataFrame) -> np.ndarray:
        p_i = self.frequency_model.predict_zero_probability(newdata)
        p_i = np.asarray(p_i, dtype=float)

        tau_i = np.empty_like(p_i, dtype=float)
        denom = 1.0 - p_i
        zero_denom = np.isclose(denom, 0.0)

        tau_i[zero_denom] = 1.0
        valid = ~zero_denom
        tau_i[valid] = (self.base_quantile - p_i[valid]) / denom[valid]

        tau_i = np.clip(tau_i, 0.0, 1.0)
        tau_i = np.where(p_i >= self.base_quantile, 0.0, tau_i)

        return tau_i

    def predict_premium(
        self,
        newdata: pd.DataFrame,
        exposure: Optional[str] = None,
    ) -> pd.Series:
        if not isinstance(newdata, pd.DataFrame):
            raise InvalidDataTypeError("newdata must be a pandas DataFrame")

        if not self.frequency_model.is_fitted():
            raise ModelNotFittedError("Frequency model must be fitted before pricing")

        tau_i = self._compute_tau(newdata)
        sev_pred = self.severity_adjuster.predict_adjusted_severity(newdata, quantiles=tau_i)

        pure_premium = np.asarray(sev_pred, dtype=float)

        if exposure is not None:
            if exposure not in newdata.columns:
                raise InvalidValueError(
                    column=exposure,
                    constraint=f"Exposure column '{exposure}' not found in newdata",
                )
            pure_premium = pure_premium * np.asarray(newdata[exposure], dtype=float)

        return pd.Series(pure_premium, index=newdata.index)

    def predict_pure_premium(
        self,
        newdata: pd.DataFrame,
    ) -> pd.Series:
        return self.predict_premium(newdata, exposure=None)
