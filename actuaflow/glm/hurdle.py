"""
Hurdle models for zero-inflated actuarial severity/frequency analysis.

Provides HurdleGamma and HurdleLognormal implementations, designed to be
consistent with BaseGLM and the existing ActuaFlow GLM API.

Author: Michael Watson
License: MPL-2.0
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from actuaflow.glm.models import BaseGLM, SeverityGLM
from actuaflow.exceptions import (
    EmptyDataError,
    InvalidDataTypeError,
    InvalidFormulaError,
    MissingColumnError,
    ModelFitError,
    ModelNotFittedError,
    InvalidPredictionTypeError,
)


class HurdleGamma(BaseGLM):
    """Hurdle model with binomial (zero vs nonzero) and positive Gamma parts."""

    def __init__(self, max_iterations: int = 100) -> None:
        super().__init__(family='gamma', link='log', max_iterations=max_iterations)
        self.binary_model_ = None
        self.positive_model_ = None
        self.binary_formula = None
        self.positive_formula = None
        self._data = None
        self._fitted = False
        self.binary_aic = None
        self.positive_aic = None
        self.combined_aic = None
        self.pct_zeros = None

    def fit(
        self,
        data: pd.DataFrame,
        binary_formula: str,
        positive_formula: str,
        **kwargs,
    ) -> "HurdleGamma":
        """Fit hurdle gamma model.

        Parameters
        ----------
        data : pd.DataFrame
            Input data containing the response and predictors.
        binary_formula : str
            Formula for zero / non-zero probability (e.g. 'y ~ x1 + x2').
        positive_formula : str
            Formula for positive outcomes only (e.g. 'y ~ x1 + x2').

        Returns
        -------
        self

        Raises
        ------
        InvalidDataTypeError, EmptyDataError,
        InvalidFormulaError, MissingColumnError,
        ModelFitError
        """
        if not isinstance(data, pd.DataFrame):
            raise InvalidDataTypeError("data must be pandas DataFrame")

        if len(data) == 0:
            raise EmptyDataError("data is empty")

        self._validate_formula(binary_formula, data)
        self._validate_formula(positive_formula, data)

        binary_resp = binary_formula.split('~')[0].strip()
        positive_resp = positive_formula.split('~')[0].strip()
        if binary_resp != positive_resp:
            raise InvalidFormulaError(
                formula=f"Response variable mismatch: {binary_resp} vs {positive_resp}"
            )

        if binary_resp not in data.columns:
            raise MissingColumnError(
                column=binary_resp,
                available_columns=data.columns.tolist()
            )

        self._data = data.copy()
        self.binary_formula = binary_formula
        self.positive_formula = positive_formula

        y = self._data[binary_resp].astype(float)
        self.pct_zeros = float((y <= 0).mean() * 100)

        # Build binary outcome for zero hurdle
        self._data['_hurdle_indicator'] = (y > 0).astype(int)
        binary_rhs = binary_formula.split('~')[1].strip()
        binary_model_formula = f"_hurdle_indicator ~ {binary_rhs}"
        try:
            binary_model = smf.glm(
                formula=binary_model_formula,
                data=self._data,
                family=sm.families.Binomial(),
            )
            self.binary_model_ = binary_model.fit(**kwargs)
        except Exception as e:
            raise ModelFitError(f"Binary part could not be fitted: {str(e)}") from e

        # Fit positive outcomes on strictly positive subset
        positive_data = self._data[self._data[binary_resp] > 0].copy()
        if len(positive_data) == 0:
            raise EmptyDataError("No positive values for positive part of hurdle model")

        try:
            self.positive_model_ = SeverityGLM(family='gamma', link='log')
            self.positive_model_.fit(positive_data, positive_formula, **kwargs)
        except Exception as e:
            raise ModelFitError(f"Positive part could not be fitted: {str(e)}") from e

        self.binary_aic = float(self.binary_model_.aic)
        # positive_model_.diagnostics() always includes aic when fitted
        self.positive_aic = float(self.positive_model_.diagnostics().get('aic', np.nan))
        self.combined_aic = float(self.binary_aic + self.positive_aic)

        self._fitted = True
        return self

    @property
    def result_(self):
        """result_ method.

        Returns
        -------
        Any
            Method return value.

        Raises
        ------
        ModelNotFittedError
            Raised when an error condition occurs."""
        if not self._fitted:
            raise ModelNotFittedError("Model must be fitted first")
        return {
            'binary': self.binary_model_,
            'positive': self.positive_model_,
            'binary_aic': self.binary_aic,
            'positive_aic': self.positive_aic,
            'combined_aic': self.combined_aic,
            'pct_zeros': self.pct_zeros,
        }

    def predict(
        self,
        newdata: pd.DataFrame = None,
        which: str = 'mean'
    ) -> np.ndarray:
        """Predict expected value, claim probability, or severity."""
        if not self._fitted:
            raise ModelNotFittedError("Model must be fitted first")

        if newdata is None:
            data = self._data
        else:
            if not isinstance(newdata, pd.DataFrame):
                raise InvalidDataTypeError("newdata must be pandas DataFrame")
            data = newdata.copy()

        # Binary component prediction: P(Y > 0)
        claim_prob = np.asarray(self.binary_model_.predict(data), dtype=np.float64)
        claim_prob = np.clip(claim_prob, 1e-12, 1 - 1e-12)

        # Positive severity prediction on all rows: conditional positive expectation
        severity_pred = np.asarray(
            self.positive_model_.predict(data, type='response'),
            dtype=np.float64,
        )

        mean_pred = claim_prob * severity_pred

        if which == 'mean':
            return mean_pred
        if which == 'claim_prob':
            return claim_prob
        if which == 'severity':
            return severity_pred

        valid_types = ['mean', 'claim_prob', 'severity']
        raise InvalidPredictionTypeError(
            requested_type=which,
            valid_types=valid_types
        )

    def diagnostics(self) -> dict:
        """Diagnostics for hurdle model."""
        if not self._fitted:
            raise ModelNotFittedError("Model must be fitted first")

        return {
            'binary_aic': self.binary_aic,
            'positive_aic': self.positive_aic,
            'combined_aic': self.combined_aic,
            'pct_zeros': self.pct_zeros,
            'binary_converged': bool(getattr(self.binary_model_, 'converged', True)),
            'positive_converged': bool(getattr(self.positive_model_, 'fitted_', True)),
        }


class HurdleLognormal(HurdleGamma):
    """Hurdle model with lognormal positive part."""

    def __init__(self, max_iterations: int = 100) -> None:
        super().__init__(max_iterations=max_iterations)

    def fit(
        self,
        data: pd.DataFrame,
        binary_formula: str,
        positive_formula: str,
        **kwargs,
    ) -> "HurdleLognormal":
        """Fit hurdle model with lognormal positive response."""
        if not isinstance(data, pd.DataFrame):
            raise InvalidDataTypeError("data must be pandas DataFrame")

        if len(data) == 0:
            raise EmptyDataError("data is empty")

        self._validate_formula(binary_formula, data)
        self._validate_formula(positive_formula, data)

        binary_resp = binary_formula.split('~')[0].strip()
        positive_resp = positive_formula.split('~')[0].strip()
        if binary_resp != positive_resp:
            raise InvalidFormulaError(
                formula=f"Response variable mismatch: {binary_resp} vs {positive_resp}"
            )

        self._data = data.copy()
        self.binary_formula = binary_formula
        self.positive_formula = positive_formula

        y = self._data[binary_resp].astype(float)
        self.pct_zeros = float((y <= 0).mean() * 100)

        self._data['_hurdle_indicator'] = (y > 0).astype(int)

        binary_rhs = binary_formula.split('~')[1].strip()
        binary_model_formula = f"_hurdle_indicator ~ {binary_rhs}"
        try:
            binary_model = smf.glm(
                formula=binary_model_formula,
                data=self._data,
                family=sm.families.Binomial(),
            )
            self.binary_model_ = binary_model.fit(**kwargs)
        except Exception as e:
            raise ModelFitError(f"Binary part could not be fitted: {str(e)}") from e

        positive_data = self._data[self._data[binary_resp] > 0].copy()
        if len(positive_data) == 0:
            raise EmptyDataError("No positive values for positive part of hurdle model")

        try:
            self.positive_model_ = SeverityGLM(family='lognormal', link='identity')
            self.positive_model_.fit(positive_data, positive_formula, **kwargs)
        except Exception as e:
            raise ModelFitError(f"Positive lognormal part could not be fitted: {str(e)}") from e

        self.binary_aic = float(self.binary_model_.aic)
        self.positive_aic = float(self.positive_model_.diagnostics().get('aic', np.nan))
        self.combined_aic = float(self.binary_aic + self.positive_aic)

        self._fitted = True
        return self

    def predict(self, newdata: pd.DataFrame = None, which: str = 'mean') -> np.ndarray:
        """predict method.

        Parameters
        ----------
        newdata : pd.DataFrame
            Description of newdata.
        which : str
            Description of which.

        Returns
        -------
        np.ndarray
            Method return value.

        Raises
        ------
        InvalidDataTypeError
            Raised when an error condition occurs.
        InvalidPredictionTypeError
            Raised when an error condition occurs.
        ModelNotFittedError
            Raised when an error condition occurs."""
        if not self._fitted:
            raise ModelNotFittedError("Model must be fitted first")

        if newdata is None:
            data = self._data
        else:
            if not isinstance(newdata, pd.DataFrame):
                raise InvalidDataTypeError("newdata must be pandas DataFrame")
            data = newdata.copy()

        claim_prob = np.asarray(self.binary_model_.predict(data), dtype=np.float64)
        claim_prob = np.clip(claim_prob, 1e-12, 1 - 1e-12)

        # Lognormal positive part: SeverityGLM back-transforms to response scale
        severity_pred = np.asarray(
            self.positive_model_.predict(data, type='response'),
            dtype=np.float64,
        )

        # Ensure lognormal adjustment: E(Y) = exp(mu + sigma^2 / 2)
        # SeverityGLM(lognormal) as built already performs exp on predictions,
        # so the output is on response scale.

        mean_pred = claim_prob * severity_pred

        if which == 'mean':
            return mean_pred
        if which == 'claim_prob':
            return claim_prob
        if which == 'severity':
            return severity_pred

        valid_types = ['mean', 'claim_prob', 'severity']
        raise InvalidPredictionTypeError(
            requested_type=which,
            valid_types=valid_types
        )
