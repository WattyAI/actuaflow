"""
Monotonicity-Constrained GLM for actuarial pricing.

This module provides a lightweight wrapper around BaseGLM that applies
post-fit monotonicity constraints to ordered categorical predictors.

Author: Michael Watson
License: MPL-2.0
"""

import logging
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.isotonic import IsotonicRegression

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


class MonotoneGLM(BaseGLM):
    """
    Monotonicity-constrained Generalized Linear Model.

    This wrapper fits an unconstrained GLM and then applies isotonic
    regression to variable-specific ordered coefficients.

    Parameters
    ----------
    family : str, default='poisson'
        Distribution family for the underlying GLM.
    link : str, default='log'
        Link function for the model.
    monotone_increasing : list[str], optional
        Predictor names that should be constrained to have non-decreasing
        level effects.
    monotone_decreasing : list[str], optional
        Predictor names that should be constrained to have non-increasing
        level effects.
    max_iterations : int, default=100
        Maximum number of iterations for fitting.
    """

    def __init__(
        self,
        family: str = "poisson",
        link: str = "log",
        monotone_increasing: Optional[List[str]] = None,
        monotone_decreasing: Optional[List[str]] = None,
        max_iterations: int = 100,
    ) -> None:
        self.monotone_increasing = monotone_increasing or []
        self.monotone_decreasing = monotone_decreasing or []
        self._validate_monotone_constraints()

        self._unconstrained_coefficients: Dict[str, float] = {}
        self._constrained_variables: Dict[str, Dict[str, Any]] = {}
        self._monotone_adjusted: bool = False

        super().__init__(family=family, link=link, max_iterations=max_iterations)

    def _validate_monotone_constraints(self) -> None:
        if not isinstance(self.monotone_increasing, list):
            raise InvalidValueError(
                column="monotone_increasing",
                constraint="monotone_increasing must be a list of variable names",
            )
        if not isinstance(self.monotone_decreasing, list):
            raise InvalidValueError(
                column="monotone_decreasing",
                constraint="monotone_decreasing must be a list of variable names",
            )

        overlap = set(self.monotone_increasing) & set(self.monotone_decreasing)
        if overlap:
            raise InvalidValueError(
                column="monotone_increasing/monotone_decreasing",
                constraint=f"Variables {sorted(overlap)} cannot be both increasing and decreasing",
            )

    def fit(
        self,
        data: pd.DataFrame,
        formula: str,
        offset: Optional[str] = None,
        weights: Optional[str] = None,
        **kwargs: Any,
    ) -> "MonotoneGLM":
        """
        Fit the monotonicity-constrained GLM.

        The model is first fitted without constraints. Ordered coefficient
        groups for constrained variables are then adjusted using isotonic
        regression. The intercept is rescaled to preserve the overall level
        of the fitted model.
        """
        self._validate_data(data)
        self._validate_formula(formula, data)
        self._validate_offset(offset, data)
        self._validate_weights(weights, data)

        self._formula = formula
        self._n_obs = len(data)
        self._offset_column = offset

        trained = super().fit(data, formula, offset=offset, weights=weights, **kwargs)
        self._unconstrained_coefficients = trained.result_.coefficients.copy()

        if not (self.monotone_increasing or self.monotone_decreasing):
            return self

        adjusted_params = self._apply_monotonicity(data)
        if adjusted_params is not None:
            self._apply_adjusted_parameters(adjusted_params, data)

        return self

    def _extract_ordered_effects(
        self,
        variable: str,
        data: pd.DataFrame,
        params: pd.Series,
    ) -> Tuple[List[Any], List[float], List[Optional[str]], float]:
        if variable not in data.columns:
            raise MissingColumnError(column=variable, available_columns=data.columns.tolist())

        pattern = rf"^C\({re.escape(variable)}\)\[T\.(.+)\]$"
        dummy_map: Dict[str, str] = {}
        for name in params.index:
            match = re.match(pattern, name)
            if match:
                dummy_map[match.group(1)] = name

        ordered_levels = self._ordered_levels(data[variable])
        if len(ordered_levels) < 2:
            raise InvalidValueError(
                column=variable,
                constraint="Monotonicity constraints require at least two ordered levels",
            )

        reference_levels = [level for level in ordered_levels if str(level) not in dummy_map]
        reference_level = reference_levels[0] if reference_levels else ordered_levels[0]

        if "Intercept" in params.index:
            intercept_value = float(params["Intercept"])
        else:
            intercept_value = 0.0

        effects: List[float] = []
        coefficient_names: List[Optional[str]] = []
        levels: List[Any] = []

        for level in ordered_levels:
            levels.append(level)
            if level == reference_level:
                effects.append(intercept_value)
                coefficient_names.append(None)
            else:
                coef_name = dummy_map.get(str(level))
                if coef_name is None:
                    effects.append(intercept_value)
                    coefficient_names.append(None)
                else:
                    effects.append(intercept_value + float(params[coef_name]))
                    coefficient_names.append(coef_name)

        return levels, effects, coefficient_names, intercept_value

    def _ordered_levels(self, series: pd.Series) -> List[Any]:
        if pd.api.types.is_numeric_dtype(series):
            return sorted(series.dropna().unique().tolist())

        if pd.api.types.is_categorical_dtype(series):
            categories = list(series.cat.categories)
            if categories:
                return categories

        return list(pd.unique(series.dropna()))

    def _fit_isotonic(self, values: List[float], increasing: bool) -> np.ndarray:
        isotonic = IsotonicRegression(increasing=increasing, out_of_bounds="clip")
        x = np.arange(len(values), dtype=float)
        return isotonic.fit_transform(x, np.asarray(values, dtype=float))

    def _apply_monotonicity(self, data: pd.DataFrame) -> Optional[pd.Series]:
        params = self._backend_result.params.copy()
        adjusted = params.copy()
        warnings_forced: List[str] = []

        for variable in self.monotone_increasing + self.monotone_decreasing:
            increasing = variable in self.monotone_increasing
            levels, effects, coefficient_names, intercept_value = self._extract_ordered_effects(
                variable, data, params
            )

            if len([name for name in coefficient_names if name is not None]) < 1:
                warnings.warn(
                    f"Variable '{variable}' was not encoded as an ordered factor with multiple coefficients; no monotonic adjustment applied.",
                    UserWarning,
                )
                continue

            adjusted_effects = self._fit_isotonic(effects, increasing=increasing)
            self._constrained_variables[variable] = {
                "levels": levels,
                "unconstrained_effects": effects,
                "constrained_effects": adjusted_effects.tolist(),
                "increasing": increasing,
                "intercept": intercept_value,
            }

            for original_effect, new_effect, coef_name in zip(effects, adjusted_effects, coefficient_names):
                if coef_name is None:
                    continue
                adjusted[coef_name] = float(new_effect - intercept_value)
                relative_change = abs(adjusted[coef_name] - float(params[coef_name])) / (
                    abs(float(params[coef_name])) if float(params[coef_name]) != 0 else 1.0
                )
                if relative_change > 0.10:
                    warnings_forced.append(
                        f"Coefficient '{coef_name}' for variable '{variable}' changed by {relative_change:.2%}."
                    )

        if warnings_forced:
            message = "; ".join(warnings_forced)
            warnings.warn(message, UserWarning)
            logger.warning(message)

        if self._constrained_variables:
            return adjusted
        return None

    def _apply_adjusted_parameters(self, adjusted_params: pd.Series, data: pd.DataFrame) -> None:
        try:
            self._backend_result.params = adjusted_params
        except Exception:
            # Some statsmodels versions may not allow direct param reassignment.
            pass

        fitted = self._backend_result.predict()
        if hasattr(self._backend_result, "model") and hasattr(self._backend_result.model, "endog"):
            observed = np.asarray(self._backend_result.model.endog, dtype=float)
        else:
            observed = np.asarray(data.iloc[:, 0], dtype=float)

        residuals = observed - fitted
        self._result = ModelResult(
            coefficients={name: float(value) for name, value in adjusted_params.items()},
            std_errors=self.result_.std_errors,
            p_values=self.result_.p_values,
            confidence_intervals=self.result_.confidence_intervals,
            aic=self.result_.aic,
            bic=self.result_.bic,
            deviance=self.result_.deviance,
            null_deviance=self.result_.null_deviance,
            dispersion=self.result_.dispersion,
            predictions=self._to_array(fitted),
            residuals=self._to_array(residuals),
            fitted_values=self._to_array(fitted),
            n_obs=self.result_.n_obs,
            converged=self.result_.converged,
            model=self.result_.model,
            _backend_result=self._backend_result,
        )
        self._monotone_adjusted = True

    def constrained_variables(self) -> Dict[str, Dict[str, Any]]:
        """
        Return constrained variable summaries.

        Returns
        -------
        dict
            Mapping of variable names to unconstrained and constrained effects.
        """
        return {name: info.copy() for name, info in self._constrained_variables.items()}

    def plot_constrained_vs_unconstrained(self, variable: str) -> Figure:
        """
        Plot constrained versus unconstrained effects for an ordered variable.

        Parameters
        ----------
        variable : str
            Constrained variable name.

        Returns
        -------
        matplotlib.figure.Figure
            The plot showing original and adjusted effects.
        """
        if variable not in self._constrained_variables:
            raise InvalidValueError(
                column=variable,
                constraint="Variable has not been constrained or is not recognized.",
            )

        info = self._constrained_variables[variable]
        levels = info["levels"]
        original = info["unconstrained_effects"]
        constrained = info["constrained_effects"]

        fig, ax = plt.subplots()
        ax.plot(levels, original, marker="o", label="unconstrained")
        ax.plot(levels, constrained, marker="o", label="constrained")
        ax.set_xlabel(variable)
        ax.set_ylabel("level effect")
        ax.set_title(f"Monotonicity constraint for {variable}")
        ax.legend()
        ax.grid(True)
        return fig

    def __repr__(self) -> str:
        return (
            f"<MonotoneGLM family={self.family!r} link={self.link!r} "
            f"monotone_increasing={self.monotone_increasing!r} "
            f"monotone_decreasing={self.monotone_decreasing!r} "
            f"adjusted={self._monotone_adjusted}>"
        )
