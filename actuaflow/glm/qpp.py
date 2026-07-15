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
    """Lightweight frequency wrapper used by QPP workflows."""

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

    def is_fitted(self) -> bool:
        return self.model_ is not None and getattr(self.model_, 'fitted_', False)


class QPPAdjuster:
    """Adjust severity predictions using quantile regression for QPP pricing."""

    def __init__(
        self,
        severity_model: QuantileGLM,
        base_quantile: float = 0.95,
        quantile_function: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
    ) -> None:
        self.severity_model = severity_model
        self.base_quantile = float(base_quantile)
        self.quantile_function = quantile_function
        self._validate_quantile(self.base_quantile)

    @staticmethod
    def _validate_quantile(value: float) -> None:
        if not 0.0 < value < 1.0:
            raise InvalidValueError(
                column="base_quantile",
                constraint="Quantile must be strictly between 0 and 1",
            )

    def _quantile_levels(self, newdata: pd.DataFrame) -> np.ndarray:
        if self.quantile_function is None:
            return np.full(len(newdata), self.base_quantile, dtype=float)

        if not isinstance(newdata, pd.DataFrame):
            raise InvalidDataTypeError("newdata must be a pandas DataFrame")

        quantiles = self.quantile_function(newdata)
        quantile_array = np.asarray(quantiles, dtype=float).reshape(-1)

        if quantile_array.size not in (1, len(newdata)):
            raise InvalidValueError(
                column="quantiles",
                constraint="Quantile function must return a scalar or array matching the number of rows in newdata",
            )

        if np.any((quantile_array <= 0.0) | (quantile_array >= 1.0)):
            raise InvalidValueError(
                column="quantiles",
                constraint="Quantile values must be between 0 and 1",
            )

        if quantile_array.size == 1:
            quantile_array = np.full(len(newdata), quantile_array.item(), dtype=float)

        return quantile_array

    def predict_adjusted_severity(
        self,
        newdata: pd.DataFrame,
        quantiles: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        if not isinstance(newdata, pd.DataFrame):
            raise InvalidDataTypeError("newdata must be a pandas DataFrame")

        if quantiles is not None:
            quantile_array = np.asarray(quantiles, dtype=float)
            if quantile_array.ndim != 1 or quantile_array.size not in (1, len(newdata)):
                raise InvalidValueError(
                    column="quantiles",
                    constraint="quantiles must be a scalar or sequence with length equal to newdata rows",
                )
            if np.any((quantile_array <= 0.0) | (quantile_array >= 1.0)):
                raise InvalidValueError(
                    column="quantiles",
                    constraint="Quantile values must be between 0 and 1",
                )
            if quantile_array.size == 1:
                quantile_array = np.full(len(newdata), quantile_array.item(), dtype=float)
        else:
            quantile_array = self._quantile_levels(newdata)

        if not self.severity_model.fitted_:
            raise ModelNotFittedError("Severity quantile model must be fitted before prediction")

        return self.severity_model.predict_at_quantiles(newdata, quantile_array)


class QPPPricer:
    """Price policies using estimated frequency and quantile-adjusted severity."""

    def __init__(
        self,
        frequency_model: FrequencyModel,
        severity_adjuster: QPPAdjuster,
    ) -> None:
        self.frequency_model = frequency_model
        self.severity_adjuster = severity_adjuster

    def predict_premium(
        self,
        newdata: pd.DataFrame,
        exposure: Optional[str] = None,
        quantiles: Optional[Sequence[float]] = None,
    ) -> pd.Series:
        if not isinstance(newdata, pd.DataFrame):
            raise InvalidDataTypeError("newdata must be a pandas DataFrame")

        if not self.frequency_model.is_fitted():
            raise ModelNotFittedError("Frequency model must be fitted before pricing")

        freq_pred = self.frequency_model.predict(newdata)
        sev_pred = self.severity_adjuster.predict_adjusted_severity(newdata, quantiles=quantiles)

        pure_premium = np.asarray(freq_pred, dtype=float) * np.asarray(sev_pred, dtype=float)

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
        quantiles: Optional[Sequence[float]] = None,
    ) -> pd.Series:
        return self.predict_premium(newdata, exposure=None, quantiles=quantiles)
