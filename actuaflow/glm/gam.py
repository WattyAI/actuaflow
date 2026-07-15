"""
Generalized Additive Models for actuarial pricing.

This module provides a lightweight GAM wrapper on top of ActuaFlow's BaseGLM
infrastructure. It supports spline-augmented formulas via patsy and optional
pygam smoothing when the library is installed.

Author: Michael Watson
License: MPL-2.0
"""

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans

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


class GAM(BaseGLM):
    """
    Generalized Additive Model wrapper.

    Supports spline smoothing and interaction detection for frequency and
    severity pricing models.

    Parameters
    ----------
    family : str, default='poisson'
        Distribution family for the underlying model.
    link : str, default='log'
        Link function for the model.
    smoothing_method : str, default='pygam'
        Smoothing backend. Supported values:
        - 'pygam': fit using ``pygam`` if installed
        - 'patsy': augment the formula with ``cr()`` spline terms and fit via
          statsmodels GLM
    max_iterations : int, default=100
        Maximum number of iterations for model fitting.
    """

    def __init__(
        self,
        family: str = "poisson",
        link: str = "log",
        smoothing_method: str = "pygam",
        max_iterations: int = 100,
    ) -> None:
        if smoothing_method not in {"pygam", "patsy"}:
            raise InvalidValueError(
                column="smoothing_method",
                constraint="smoothing_method must be 'pygam' or 'patsy'",
            )

        self.smoothing_method = smoothing_method
        self._smooth_terms: Dict[str, Dict[str, Any]] = {}
        self._pygam_predictors: List[str] = []
        self._training_data: Optional[pd.DataFrame] = None
        self._pygam_design_matrix: Optional[np.ndarray] = None
        self._pygam_term_map: Dict[str, List[int]] = {}
        self._pygam_response: Optional[np.ndarray] = None
        self._pygam_feature_names: List[str] = []

        super().__init__(family=family, link=link, max_iterations=max_iterations)
        self._offset_column: Optional[str] = None

    def fit(
        self,
        data: pd.DataFrame,
        formula: str,
        smooth_terms: Optional[Dict[str, Dict[str, Any]]] = None,
        offset: Optional[str] = None,
        weights: Optional[str] = None,
        **kwargs: Any,
    ) -> "GAM":
        """
        Fit a GAM model using spline smoothing.

        Parameters
        ----------
        data : pd.DataFrame
            Training dataset containing all variables used in the formula.
        formula : str
            R-style formula for the response and predictors.
        smooth_terms : dict, optional
            Mapping of variable names to smoothing options.
            Example: ``{'age': {'type': 'cr', 'df': 5}}``.
        offset : str, optional
            Offset column for exposure-based frequency models.
        weights : str, optional
            Observation weights column name.
        **kwargs : Any
            Additional arguments passed to the underlying fit routine.

        Returns
        -------
        GAM
            Fitted GAM instance.
        """
        self._validate_data(data)
        self._validate_formula(formula, data)
        self._validate_offset(offset, data)
        self._validate_weights(weights, data)

        self._formula = formula
        self._n_obs = len(data)
        self._offset_column = offset
        self._smooth_terms = smooth_terms or {}
        self._training_data = data.copy()

        self._validate_smooth_terms(self._smooth_terms)

        if self.smoothing_method == "patsy":
            formula = self._build_patsy_formula(formula, self._smooth_terms)
            return super().fit(data, formula, offset=offset, weights=weights, **kwargs)  # type: ignore[return-value]

        return self._fit_with_pygam(data, formula, offset=offset, weights=weights, **kwargs)

    def _validate_smooth_terms(self, smooth_terms: Dict[str, Dict[str, Any]]) -> None:
        if not isinstance(smooth_terms, dict):
            raise InvalidValueError(
                column="smooth_terms",
                constraint="smooth_terms must be a dictionary",
            )

        for variable, spec in smooth_terms.items():
            if not isinstance(variable, str) or not variable:
                raise InvalidValueError(
                    column="smooth_terms",
                    constraint="smooth term names must be non-empty strings",
                )
            if not isinstance(spec, dict):
                raise InvalidValueError(
                    column=f"smooth_terms[{variable}]",
                    constraint="smooth term specification must be a dictionary",
                )
            if spec.get("type") != "cr":
                raise InvalidValueError(
                    column=f"smooth_terms[{variable}].type",
                    constraint="Only 'cr' cubic regression splines are supported",
                )
            df = spec.get("df", 5)
            if not isinstance(df, int) or df < 1:
                raise InvalidValueError(
                    column=f"smooth_terms[{variable}].df",
                    constraint="df must be a positive integer",
                )

    def _build_patsy_formula(
        self,
        formula: str,
        smooth_terms: Dict[str, Dict[str, Any]],
    ) -> str:
        lhs, rhs = formula.split("~", 1)
        rhs = rhs.strip()

        for variable, spec in smooth_terms.items():
            if re.search(rf"C\(\s*{re.escape(variable)}\s*\)", rhs):
                raise InvalidValueError(
                    column=f"smooth_terms[{variable}]",
                    constraint="Smoothing categorical variables with patsy is not supported",
                )

            df = int(spec.get("df", 5))
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(variable)}(?![A-Za-z0-9_])"
            rhs = re.sub(pattern, f"cr({variable}, df={df})", rhs)

        return f"{lhs.strip()} ~ {rhs}"

    def _extract_predictor_variables(self, formula: str) -> List[str]:
        rhs = formula.split("~", 1)[1]
        tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", rhs)
        ignore = {"C", "cr", "I", "np"}
        return sorted({token for token in tokens if token not in ignore})

    def _build_pygam_design_matrix(
        self,
        data: pd.DataFrame,
        predictors: Sequence[str],
    ) -> Tuple[pd.DataFrame, Dict[str, str]]:
        design = data.loc[:, list(predictors)].copy()
        if design.empty:
            raise InvalidFormulaError(
                formula=self._formula or "",
                reason="No predictor columns found for GAM design matrix",
            )

        categorical = [
            col
            for col in design.columns
            if not pd.api.types.is_numeric_dtype(design[col])
        ]

        design = pd.get_dummies(
            design,
            columns=categorical,
            drop_first=False,
            prefix_sep="__",
            dtype=float,
        )
        column_mapping: Dict[str, str] = {}
        for column in design.columns:
            if "__" in column:
                original = column.split("__", 1)[0]
            else:
                original = column
            column_mapping[column] = original

        return design, column_mapping

    def _build_pygam_terms(
        self,
        design: pd.DataFrame,
        column_mapping: Dict[str, str],
    ) -> List[Any]:
        try:
            from pygam import l, s
        except ImportError as exc:
            raise ImportError(
                "pygam is required for smoothing_method='pygam'. Install it via pip."
            ) from exc

        terms: List[Any] = []
        self._pygam_term_map = {}

        for index, column in enumerate(design.columns):
            original = column_mapping[column]
            if original in self._smooth_terms:
                if len(
                    [name for name, origin in column_mapping.items() if origin == original]
                ) != 1:
                    raise InvalidValueError(
                        column=original,
                        constraint="pygam smoothing only supports numeric variables",
                    )
                df = int(self._smooth_terms[original].get("df", 5))
                terms.append(s(index, n_splines=df, spline_order=3))
                self._pygam_term_map[original] = [index]
            else:
                terms.append(l(index))
                self._pygam_term_map.setdefault(original, []).append(index)

        return terms

    def _fit_with_pygam(
        self,
        data: pd.DataFrame,
        formula: str,
        offset: Optional[str],
        weights: Optional[str],
        **kwargs: Any,
    ) -> "GAM":
        try:
            from pygam import GammaGAM, PoissonGAM
        except ImportError as exc:
            raise ImportError(
                "pygam is required for smoothing_method='pygam'. Install it via pip."
            ) from exc

        response = formula.split("~", 1)[0].strip()
        predictors = self._extract_predictor_variables(formula)

        design, column_mapping = self._build_pygam_design_matrix(data, predictors)
        self._pygam_predictors = predictors
        self._pygam_feature_names = list(design.columns)
        self._pygam_design_matrix = design.values
        self._pygam_response = self._to_array(data[response])

        if self.family == "poisson":
            gam_cls = PoissonGAM
        elif self.family == "gamma":
            gam_cls = GammaGAM
        else:
            raise InvalidFamilyError(
                f"pygam smoothing currently supports only 'poisson' and 'gamma' families, got '{self.family}'"
            )

        terms = self._build_pygam_terms(design, column_mapping)
        gam = gam_cls(terms=terms, fit_intercept=True)

        fit_kwargs: Dict[str, Any] = {}
        if weights is not None:
            fit_kwargs["weights"] = self._to_array(data[weights])

        try:
            gam.fit(self._pygam_design_matrix, self._pygam_response, **fit_kwargs)
        except Exception as exc:
            self._reset_state()
            raise ModelFitError(f"GAM fit failed: {exc}") from exc

        fitted_values = gam.predict(self._pygam_design_matrix)
        residuals = self._pygam_response - fitted_values
        stats = getattr(gam, "statistics_", {}) or {}

        coefficient_names = [f"coef_{i}" for i in range(len(gam.coef_))]
        coefficients = {name: float(value) for name, value in zip(coefficient_names, gam.coef_)}
        std_errors = {
            name: float(value)
            for name, value in zip(
                coefficient_names,
                stats.get("se", [np.nan] * len(coefficient_names)),
            )
        }

        self._backend_result = gam
        self._result = ModelResult(
            coefficients=coefficients,
            std_errors=std_errors,
            p_values={name: np.nan for name in coefficient_names},
            confidence_intervals={name: (np.nan, np.nan) for name in coefficient_names},
            aic=float(stats.get("AIC", np.nan)),
            bic=float(stats.get("UBRE", np.nan)),
            deviance=float(stats.get("deviance", np.nan)),
            null_deviance=float(np.nan),
            dispersion=float(np.nan),
            predictions=self._to_array(fitted_values),
            residuals=self._to_array(residuals),
            fitted_values=self._to_array(fitted_values),
            n_obs=len(data),
            converged=True,
            model=gam,
            _backend_result=gam,
        )

        return self

    def predict(
        self,
        newdata: Optional[pd.DataFrame] = None,
        type: str = "response",
    ) -> np.ndarray:
        """
        Generate predictions from the fitted GAM.

        Parameters
        ----------
        newdata : pd.DataFrame, optional
            New predictor data.
        type : str, default='response'
            Prediction scale: 'response' or 'link'.

        Returns
        -------
        np.ndarray
            Predicted values.
        """
        if self.smoothing_method == "pygam":
            if self._backend_result is None:
                raise ModelNotFittedError()
            if newdata is None:
                if self._pygam_design_matrix is None:
                    raise ModelNotFittedError()
                values = self._backend_result.predict(self._pygam_design_matrix)
            else:
                predictors = self._pygam_predictors
                design, _ = self._build_pygam_design_matrix(newdata, predictors)
                values = self._backend_result.predict(design.values)

            if type == "link":
                if self.link != "log":
                    raise InvalidValueError(
                        column="type",
                        constraint="link predictions are only supported for log link in GAM",
                    )
                return self._to_array(np.log(values))

            return self._to_array(values)

        return super().predict(newdata, type)

    def plot_smooth(self, term: str, partial_residuals: bool = True) -> plt.Figure:
        """
        Plot the smooth effect for a single term.

        Parameters
        ----------
        term : str
            Predictor term to plot.
        partial_residuals : bool, default=True
            Whether to include partial residuals on the plot.

        Returns
        -------
        matplotlib.figure.Figure
            Figure containing the smooth plot.
        """
        if self._formula is None:
            raise ModelNotFittedError()

        if self._training_data is None:
            raise ModelNotFittedError("Training data not available for plot_smooth")

        pd_frame = self.partial_dependence(term, self._training_data)
        fig, ax = plt.subplots()
        ax.plot(pd_frame[term], pd_frame["prediction"], label="partial dependence")
        ax.set_xlabel(term)
        ax.set_ylabel("predicted")
        ax.set_title(f"Smooth effect for {term}")

        if partial_residuals and self.smoothing_method == "pygam" and self._pygam_response is not None:
            term_values = self._get_term_values_from_data(term)
            if term_values is not None:
                residuals = self._pygam_response - self._backend_result.predict(self._pygam_design_matrix)
                ax.scatter(term_values, residuals, alpha=0.3, label="partial residuals")
                ax.legend()

        return fig

    def _get_term_values_from_data(self, term: str) -> Optional[np.ndarray]:
        if self._pygam_design_matrix is None or term not in self._pygam_predictors:
            return None
        try:
            return self._pygam_design_matrix[:, self._pygam_feature_names.index(term)]
        except ValueError:
            return None

    def partial_dependence(
        self,
        term: str,
        data: pd.DataFrame,
        n_points: int = 100,
    ) -> pd.DataFrame:
        """
        Compute partial dependence for a single term.

        Parameters
        ----------
        term : str
            Predictor term for partial dependence.
        data : pd.DataFrame
            Dataset used to fix other variables.
        n_points : int, default=100
            Number of points in the grid.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns [term, prediction].
        """
        if self._formula is None:
            raise ModelNotFittedError()
        if term not in data.columns:
            raise MissingColumnError(column=term, available_columns=data.columns.tolist())
        if not pd.api.types.is_numeric_dtype(data[term]):
            raise InvalidValueError(
                column=term,
                constraint="partial_dependence only supports numeric terms",
            )

        grid = np.linspace(data[term].min(), data[term].max(), n_points)
        fixed = self._build_partial_dependence_grid(data, term, grid)
        predictions = self.predict(fixed)

        return pd.DataFrame({term: grid, "prediction": predictions})

    def _build_partial_dependence_grid(
        self,
        data: pd.DataFrame,
        term: str,
        grid: np.ndarray,
    ) -> pd.DataFrame:
        base: Dict[str, Any] = {}
        for column in data.columns:
            if column == term:
                continue
            if pd.api.types.is_numeric_dtype(data[column]):
                base[column] = float(data[column].median())
            else:
                base[column] = data[column].mode().iloc[0]

        partial = pd.DataFrame([base] * len(grid))
        partial[term] = grid
        return partial

    def bin_smooth_for_glm(
        self,
        term: str,
        data: pd.DataFrame,
        n_bins: int = 5,
    ) -> pd.DataFrame:
        """
        Bin a smooth term into discrete GLM cut points.

        Parameters
        ----------
        term : str
            Smooth predictor term to bin.
        data : pd.DataFrame
            Dataset containing the term.
        n_bins : int, default=5
            Number of target bins.

        Returns
        -------
        pd.DataFrame
            Cutpoints and bin summaries.
        """
        if term not in data.columns:
            raise MissingColumnError(column=term, available_columns=data.columns.tolist())

        values = pd.to_numeric(data[term], errors="coerce")
        if values.isnull().any():
            raise InvalidValueError(
                column=term,
                constraint="Term values must be numeric for binning",
            )

        pd_values = self.partial_dependence(term, data, n_points=len(data))["prediction"].values.reshape(-1, 1)
        kmeans = KMeans(n_clusters=min(n_bins, len(pd_values)), random_state=0)
        labels = kmeans.fit_predict(pd_values)

        clusters: List[Dict[str, Any]] = []
        for cluster_id in sorted(set(labels), key=lambda c: kmeans.cluster_centers_[c][0]):
            cluster_mask = labels == cluster_id
            cluster_values = values[cluster_mask]
            clusters.append(
                {
                    "bin": int(cluster_id),
                    "count": int(cluster_mask.sum()),
                    "lower": float(cluster_values.min()),
                    "upper": float(cluster_values.max()),
                    "mean_term": float(cluster_values.mean()),
                    "mean_effect": float(pd_values[cluster_mask].mean()),
                }
            )

        return pd.DataFrame(clusters)

    def interaction_detection(
        self,
        data: pd.DataFrame,
        response_col: str,
        candidate_pairs: List[Tuple[str, str]],
        method: str = "regression_tree",
    ) -> pd.DataFrame:
        """
        Detect interaction improvements for candidate variable pairs.

        Parameters
        ----------
        data : pd.DataFrame
            Dataset containing response and candidate variables.
        response_col : str
            Response variable name.
        candidate_pairs : list of tuple
            Candidate predictor pairs to test.
        method : str, default='regression_tree'
            Detection method. Only 'regression_tree' is supported.

        Returns
        -------
        pd.DataFrame
            DataFrame with interaction AIC comparisons and improvement flags.
        """
        if response_col not in data.columns:
            raise MissingColumnError(column=response_col, available_columns=data.columns.tolist())
        if method != "regression_tree":
            raise InvalidValueError(
                column="method",
                constraint="Only 'regression_tree' method is supported",
            )

        results: List[Dict[str, Any]] = []
        family = self._get_family_and_link()
        offset_array = None
        if self._offset_column is not None:
            if self._offset_column not in data.columns:
                raise MissingColumnError(
                    column=self._offset_column,
                    available_columns=data.columns.tolist(),
                )
            offset_array = data[self._offset_column]

        for term_a, term_b in candidate_pairs:
            if term_a not in data.columns or term_b not in data.columns:
                raise MissingColumnError(
                    column=term_a if term_a not in data.columns else term_b,
                    available_columns=data.columns.tolist(),
                )

            a_term = self._format_interaction_term(data, term_a)
            b_term = self._format_interaction_term(data, term_b)
            baseline_formula = f"{response_col} ~ {a_term} + {b_term}"
            interaction_formula = f"{response_col} ~ {a_term} * {b_term}"

            baseline = smf.glm(
                formula=baseline_formula,
                data=data,
                family=family,
                offset=offset_array,
            ).fit()
            interaction = smf.glm(
                formula=interaction_formula,
                data=data,
                family=family,
                offset=offset_array,
            ).fit()

            delta_aic = float(baseline.aic - interaction.aic)
            results.append(
                {
                    "term_a": term_a,
                    "term_b": term_b,
                    "baseline_aic": float(baseline.aic),
                    "interaction_aic": float(interaction.aic),
                    "delta_aic": delta_aic,
                    "flag_improvement": delta_aic > 2.0,
                }
            )

        return pd.DataFrame(results)

    def _format_interaction_term(self, data: pd.DataFrame, term: str) -> str:
        if pd.api.types.is_numeric_dtype(data[term]):
            return term
        return f"C({term})"

    def __repr__(self) -> str:
        return (
            f"<GAM family={self.family!r} link={self.link!r} "
            f"method={self.smoothing_method!r} fitted={self.fitted_}>"
        )
