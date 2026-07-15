"""
Quantile regression wrapper for actuarial severity modeling.

This module provides a simple QuantileGLM that uses statsmodels QuantReg
for conditional quantile estimation and fan plots for severity analysis.

Author: Michael Watson
License: MPL-2.0
"""

import logging
from typing import Any, Dict, List, Optional, Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from actuaflow.exceptions import (
    EmptyDataError,
    InvalidDataTypeError,
    InvalidFormulaError,
    InvalidValueError,
    MissingColumnError,
    ModelFitError,
    ModelNotFittedError,
)
from actuaflow.glm.models import BaseGLM, ModelResult

logger = logging.getLogger(__name__)


class QuantileGLM(BaseGLM):
    """
    Quantile regression wrapper using statsmodels QuantReg.

    Parameters
    ----------
    quantile : float, default=0.75
        Quantile level to estimate. Must be between 0 and 1.
    solver : str, default='statsmodels'
        Backend solver. Currently only 'statsmodels' is supported.
    max_iterations : int, default=100
        Maximum number of iterations for fitting.
    """

    def __init__(
        self,
        quantile: float = 0.75,
        solver: str = "statsmodels",
        max_iterations: int = 100,
    ) -> None:
        self.quantile = float(quantile)
        self.solver = solver.lower()
        self._pseudo_r2: Optional[float] = None
        self._training_data: Optional[pd.DataFrame] = None
        self._fit_kwargs: Dict[str, Any] = {}
        self._check_parameters()
        super().__init__(family="gaussian", link="identity", max_iterations=max_iterations)

    def _check_parameters(self) -> None:
        if not 0 < self.quantile < 1:
            raise InvalidValueError(
                column="quantile",
                constraint="quantile must be between 0 and 1",
            )
        if self.solver != "statsmodels":
            raise InvalidValueError(
                column="solver",
                constraint="Only solver='statsmodels' is supported",
            )

    def fit(
        self,
        data: pd.DataFrame,
        formula: str,
        **kwargs: Any,
    ) -> "QuantileGLM":
        """
        Fit a quantile regression model.

        Parameters
        ----------
        data : pd.DataFrame
            Training data containing all variables in the formula.
        formula : str
            R-style formula describing the response and predictors.
        **kwargs : Any
            Additional keyword arguments passed to QuantReg.fit().

        Returns
        -------
        QuantileGLM
            Fitted quantile regression instance.
        """
        self._validate_data(data)
        self._validate_formula(formula, data)

        self._formula = formula
        self._n_obs = len(data)
        self._offset_column = None

        try:
            model = smf.quantreg(formula=formula, data=data)
            fitted = model.fit(q=self.quantile, **kwargs)
        except Exception as exc:
            self._reset_state()
            raise ModelFitError(f"Failed to fit QuantileGLM: {exc}") from exc

        self._training_data = data.copy()
        self._fit_kwargs = kwargs.copy()
        predictions = self._to_array(fitted.predict(data))
        residuals = self._to_array(data[formula.split("~", 1)[0].strip()]) - predictions
        self._pseudo_r2 = self._compute_pseudo_r2(data, predictions)

        self._backend_result = fitted
        self._result = ModelResult(
            coefficients={name: float(value) for name, value in fitted.params.items()},
            std_errors={name: float(value) for name, value in fitted.bse.items()},
            p_values={name: float(value) for name, value in fitted.pvalues.items()},
            confidence_intervals={
                name: (float(ci[0]), float(ci[1]))
                for name, ci in zip(fitted.params.index, fitted.conf_int().values)
            },
            aic=float(getattr(fitted, "aic", np.nan)),
            bic=float(getattr(fitted, "bic", np.nan)),
            deviance=float(np.nan),
            null_deviance=float(np.nan),
            dispersion=float(np.nan),
            predictions=predictions,
            residuals=residuals,
            fitted_values=predictions,
            n_obs=int(fitted.nobs),
            converged=True,
            model=fitted,
            _backend_result=fitted,
        )

        return self

    def _pinball_loss(self, actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
        residual = actual - predicted
        q = self.quantile
        return np.where(residual >= 0, q * residual, (q - 1) * residual)

    def _compute_pseudo_r2(self, data: pd.DataFrame, predictions: np.ndarray) -> float:
        response = self._to_array(data[self._formula.split("~", 1)[0].strip()])
        fitted_loss = np.sum(self._pinball_loss(response, predictions))
        null_value = np.quantile(response, self.quantile)
        null_loss = np.sum(self._pinball_loss(response, np.full_like(response, null_value)))
        if null_loss == 0:
            return 0.0
        return float(1.0 - (fitted_loss / null_loss))

    @property
    def pseudo_r2(self) -> Optional[float]:
        """Return the pseudo R-squared for the fitted quantile regression."""
        if self._result is None:
            return None
        return self._pseudo_r2

    def predict_quantile(self, newdata: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Predict the fitted quantile for new observations.

        Parameters
        ----------
        newdata : pd.DataFrame, optional
            New data for prediction. If None, predictions for training data
            are returned.

        Returns
        -------
        np.ndarray
            Predicted quantile responses.
        """
        if not self.fitted_:
            raise ModelNotFittedError()

        if newdata is None:
            return self._result.predictions
        return self._to_array(self._backend_result.predict(newdata))

    def predict_at_quantiles(
        self,
        newdata: pd.DataFrame,
        quantiles: Sequence[float],
    ) -> np.ndarray:
        """
        Predict values for variable quantiles at each observation.

        This method supports observation-specific quantile levels. If
        `quantiles` has the same length as `newdata`, each row receives its
        own quantile estimate. If `quantiles` is shorter, the returned matrix
        has shape (n_rows, n_quantiles).
        """
        if not self.fitted_:
            raise ModelNotFittedError()
        if self._training_data is None or self._formula is None:
            raise ModelNotFittedError("Training data is required for dynamic quantile prediction")
        if newdata is None or len(newdata) == 0:
            raise InvalidValueError(
                column="newdata",
                constraint="newdata must be a non-empty DataFrame",
            )
        if not isinstance(newdata, pd.DataFrame):
            raise InvalidDataTypeError(
                column="newdata",
                constraint="newdata must be a pandas DataFrame",
            )

        quantile_array = np.asarray(quantiles, dtype=float)
        if quantile_array.ndim != 1 or quantile_array.size == 0:
            raise InvalidValueError(
                column="quantiles",
                constraint="quantiles must be a non-empty one-dimensional sequence",
            )

        # Handle observation-specific quantiles
        if quantile_array.size == len(newdata):
            unique_quantiles, inverse = np.unique(quantile_array, return_inverse=True)
            predictions = np.zeros(len(newdata), dtype=float)
            for idx, uq in enumerate(unique_quantiles):
                mask = inverse == idx
                if uq <= 0.0:
                    quantile_preds = np.full(len(newdata), float(np.min(self._training_data[self._formula.split("~", 1)[0].strip()])))
                elif uq >= 1.0:
                    quantile_preds = np.full(len(newdata), float(np.max(self._training_data[self._formula.split("~", 1)[0].strip()])))
                else:
                    temp_model = QuantileGLM(quantile=uq, solver=self.solver, max_iterations=self.max_iterations)
                    temp_model.fit(self._training_data, self._formula, **self._fit_kwargs)
                    quantile_preds = temp_model.predict_quantile(newdata)
                predictions[mask] = quantile_preds[mask]
            return predictions

        # Handle multiple fixed quantiles
        predictions = []
        for uq in quantile_array:
            if uq <= 0.0:
                predictions.append(
                    np.full(len(newdata), float(np.min(self._training_data[self._formula.split("~", 1)[0].strip()])))
                )
            elif uq >= 1.0:
                predictions.append(
                    np.full(len(newdata), float(np.max(self._training_data[self._formula.split("~", 1)[0].strip()])))
                )
            else:
                temp_model = QuantileGLM(q=uq, solver=self.solver, max_iterations=self.max_iterations)
                temp_model.fit(self._training_data, self._formula, **self._fit_kwargs)
                predictions.append(temp_model.predict_quantile(newdata))

        return np.column_stack(predictions)

    def multiple_quantiles(
        self,
        data: pd.DataFrame,
        formula: str,
        quantiles: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """
        Fit multiple quantile regression models and return predictions.

        Parameters
        ----------
        data : pd.DataFrame
            Data for fitting predictions.
        formula : str
            Formula to use for each quantile model.
        quantiles : list of float, optional
            Quantiles to estimate. Default: [0.25, 0.5, 0.75, 0.9, 0.95].
        **kwargs : Any
            Additional keyword arguments passed to each QuantReg.fit call.

        Returns
        -------
        pd.DataFrame
            DataFrame containing predictions for each quantile.
        """
        quantiles = quantiles or [0.25, 0.5, 0.75, 0.9, 0.95]
        self._validate_data(data)
        self._validate_formula(formula, data)

        predictions = pd.DataFrame(index=data.index)
        for q in quantiles:
            quantile_model = QuantileGLM(quantile=q, solver=self.solver, max_iterations=self.max_iterations)
            quantile_model.fit(data, formula, **kwargs)
            predictions[f"q_{q}"] = quantile_model.predict_quantile(data)

        return predictions

    def plot_quantile_fan(
        self,
        data: pd.DataFrame,
        variable: str,
        quantiles: Optional[Sequence[float]] = None,
    ) -> Figure:
        """
        Plot a quantile fan for a single predictor variable.

        Parameters
        ----------
        data : pd.DataFrame
            Data used to compute the fan plot.
        variable : str
            Numeric predictor to plot.
        quantiles : list of float, optional
            Quantiles to display. Default: [0.1, 0.25, 0.5, 0.75, 0.9].

        Returns
        -------
        matplotlib.figure.Figure
            Figure with quantile fan plot.
        """
        if variable not in data.columns:
            raise MissingColumnError(column=variable, available_columns=data.columns.tolist())
        if not pd.api.types.is_numeric_dtype(data[variable]):
            raise InvalidValueError(
                column=variable,
                constraint="plot_quantile_fan only supports numeric predictor variables",
            )
        if self._formula is None:
            raise ModelNotFittedError("QuantileGLM must be fitted before plotting a quantile fan")

        quantiles = quantiles or [0.1, 0.25, 0.5, 0.75, 0.9]
        predictions = self.multiple_quantiles(data, self._formula, quantiles=quantiles)

        plot_data = data[[variable]].copy()
        plot_data = plot_data.assign(**predictions)
        plot_data = plot_data.sort_values(by=variable)

        fig = Figure()
        FigureCanvas(fig)
        ax = fig.add_subplot(1, 1, 1)
        for q in quantiles:
            ax.plot(plot_data[variable], plot_data[f"q_{q}"], label=f"q={q}")

        ax.set_xlabel(variable)
        ax.set_ylabel("Predicted quantile")
        ax.set_title(f"Quantile fan for {variable}")
        ax.legend(title="Quantiles")
        ax.grid(True)
        return fig

    def __repr__(self) -> str:
        return (
            f"<QuantileGLM quantile={self.quantile:.2f} solver={self.solver!r} "
            f"fitted={self.fitted_}>"
        )
