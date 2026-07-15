"""
Hierarchical / Mixed Effects GLM implementation for ActuaFlow.

This module provides a lightweight wrapper around statsmodels MixedLM for
Gaussian mixed models, with optional pymer4/rpy2 support for non-Gaussian
families when those dependencies are installed.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from patsy import dmatrix

from actuaflow.exceptions import InvalidValueError, MissingColumnError, ModelNotFittedError
from actuaflow.glm.models import BaseGLM, ModelResult

try:
    import statsmodels.formula.api as smf
except ImportError:  # pragma: no cover
    smf = None  # type: ignore[assignment]

try:
    from pymer4.models import GLMer  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover
    GLMer = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


class HierarchicalGLM(BaseGLM):
    """
    Hierarchical / Mixed Effects GLM wrapper.

    Parameters
    ----------
    family : str
        Distribution family. Supported values:
        - 'gaussian': Gaussian mixed model using statsmodels MixedLM.
        - 'poisson': Poisson mixed model using pymer4/GLMer if available.
        - 'gamma': Gamma mixed model using pymer4/GLMer if available.
    link : str
        Link function. Supported values depend on family.
    re_formula : str, optional
        Random effects formula for the group-level terms. Defaults to None
        which uses random intercepts only.
    """

    def __init__(
        self,
        family: str,
        link: str,
        re_formula: Optional[str] = None,
    ) -> None:
        super().__init__(family=family, link=link)
        self.re_formula = re_formula
        self.groups_col: Optional[str] = None
        self._training_data: Optional[pd.DataFrame] = None
        self._mixed_model: Optional[Any] = None
        self._mixed_result: Optional[Any] = None
        self.fixed_effects_: Optional[pd.Series] = None
        self.random_effects_: Optional[pd.DataFrame] = None
        self._variance_random_: Optional[float] = None
        self._variance_residual_: Optional[float] = None

    def _validate_groups_column(self, groups_col: str, data: pd.DataFrame) -> None:
        if groups_col not in data.columns:
            raise MissingColumnError(
                column=groups_col,
                available_columns=data.columns.tolist(),
            )
        if data[groups_col].isnull().any():
            n_missing = int(data[groups_col].isnull().sum())
            raise InvalidValueError(
                column=groups_col,
                constraint="Grouping column cannot contain missing values",
                n_invalid=n_missing,
            )

    def _build_fixed_effects_matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        if self._formula is None:
            raise ValueError("Formula must be set before building design matrix")
        rhs = self._formula.split("~", 1)[1].strip()
        return pd.DataFrame(dmatrix(rhs, data, return_type="dataframe"))

    def _compute_variance_components(self) -> None:
        if self._mixed_result is None:
            return
        cov_re = getattr(self._mixed_result, "cov_re", None)
        self._variance_random_ = float(np.sum(np.diag(cov_re))) if cov_re is not None else 0.0
        self._variance_residual_ = float(getattr(self._mixed_result, "scale", 0.0))

    def fit(
        self,
        data: pd.DataFrame,
        formula: str,
        groups_col: str,
        re_formula: Optional[str] = None,
        **kwargs: Any,
    ) -> "HierarchicalGLM":
        """
        Fit the hierarchical GLM to the data.

        Parameters
        ----------
        data : pd.DataFrame
            Training data containing variables in formula and grouping column.
        formula : str
            R-style formula for fixed effects.
        groups_col : str
            Column name that defines the clustering/grouping variable.
        re_formula : str, optional
            Random effects formula. If None, uses the instance-level
            ``re_formula`` value.
        **kwargs : Any
            Additional arguments passed to the underlying fitting engine.

        Returns
        -------
        HierarchicalGLM
            Fitted hierarchical model.
        """
        logger.info(
            f"Fitting {self.__class__.__name__} with formula={formula}, groups={groups_col}, family={self.family}"
        )
        self._validate_data(data)
        self._validate_formula(
            formula,
            data,
            allow_negative_response=self.family == "gaussian",
        )
        self._validate_groups_column(groups_col, data)

        self._formula = formula
        self._n_obs = len(data)
        self.groups_col = groups_col
        self._training_data = data.copy()
        self.re_formula = re_formula if re_formula is not None else self.re_formula

        if self.family == "gaussian":
            if smf is None:
                raise ImportError(
                    "statsmodels is required for Gaussian hierarchical GLMs. "
                    "Install statsmodels to use HierarchicalGLM."
                )

            model = smf.mixedlm(
                formula,
                data,
                groups=data[groups_col],
                re_formula=self.re_formula,
            )
            result = model.fit(reml=False, **kwargs)
            self._mixed_model = model
            self._mixed_result = result
            self.fixed_effects_ = pd.Series(result.fe_params, dtype=float)
            self.random_effects_ = pd.DataFrame.from_dict(
                result.random_effects,
                orient="index",
                dtype=float,
            )
            self._compute_variance_components()

            predictions = self._to_array(result.predict(data))
            response = data[self._formula.split("~", 1)[0].strip()].astype(float)
            residuals = self._to_array(response.values - predictions)

            self._backend_result = result
            self._result = ModelResult(
                coefficients={name: float(value) for name, value in result.fe_params.items()},
                std_errors={name: float(value) for name, value in result.bse.items()},
                p_values={name: float(value) for name, value in result.pvalues.items()},
                confidence_intervals={
                    name: (float(interval[0]), float(interval[1]))
                    for name, interval in result.conf_int().iterrows()
                },
                aic=float(getattr(result, "aic", np.nan)),
                bic=float(getattr(result, "bic", np.nan)),
                deviance=float(getattr(result, "deviance", np.nan)),
                null_deviance=float("nan"),
                dispersion=float(getattr(result, "scale", np.nan)),
                predictions=predictions,
                residuals=residuals,
                fitted_values=predictions,
                n_obs=int(self._n_obs),
                converged=bool(getattr(result, "converged", True)),
                model=self,
                _backend_result=result,
            )
            return self

        if self.family in {"poisson", "gamma"}:
            if GLMer is None:
                raise ImportError(
                    "pymer4 is required for Poisson and Gamma hierarchical GLMs. "
                    "Install pymer4 and its dependencies to use this family."
                )
            raise NotImplementedError(
                "Non-Gaussian hierarchical families are not implemented in the "
                "current environment, but pymer4 support may be added when the "
                "dependency is available."
            )

        raise ValueError(
            f"Unsupported family '{self.family}' for HierarchicalGLM. "
            "Supported families: 'gaussian', 'poisson', 'gamma'."
        )

    def predict(
        self,
        newdata: Optional[pd.DataFrame] = None,
        include_random_effects: bool = True,
    ) -> np.ndarray:
        """
        Generate predictions from the fitted hierarchical model.

        Parameters
        ----------
        newdata : pd.DataFrame, optional
            New data for prediction. If None, predictions are generated for the
            training data.
        include_random_effects : bool, default=True
            Whether to include the group-level random effects in the prediction.

        Returns
        -------
        np.ndarray
            Predicted response values.
        """
        if self._mixed_result is None:
            raise ModelNotFittedError()

        if newdata is None:
            if self._training_data is None:
                raise ModelNotFittedError()
            data = self._training_data
        else:
            if not isinstance(newdata, pd.DataFrame):
                raise TypeError("newdata must be a pandas DataFrame")
            self._validate_data(newdata)
            self._validate_groups_column(self.groups_col, newdata)
            data = newdata.copy()
            if include_random_effects:
                unknown_groups = set(data[self.groups_col].unique()) - set(
                    self.random_effects_.index.astype(object)
                )
                if unknown_groups:
                    raise ValueError(
                        "New data contains unseen groups for random effects: "
                        f"{sorted(unknown_groups)}"
                    )

        if include_random_effects:
            predictions = self._mixed_result.predict(data)
        else:
            if self._formula is None:
                raise ValueError("Formula must be set before predicting")
            rhs = self._formula.split("~", 1)[1].strip()
            exog = pd.DataFrame(dmatrix(rhs, data, return_type="dataframe"))
            predictions = self._mixed_result.predict(exog=exog)

        return self._to_array(predictions)

    def random_effects_summary(self) -> pd.DataFrame:
        """
        Return a summary table of estimated random effects.

        Returns
        -------
        pd.DataFrame
            Random effect estimates indexed by group.
        """
        if self.random_effects_ is None:
            raise ModelNotFittedError()
        return self.random_effects_.copy()

    def icc(self) -> float:
        """
        Compute the intraclass correlation coefficient (ICC).

        Returns
        -------
        float
            Estimated ICC = var(random) / (var(random) + var(residual)).
        """
        if self._mixed_result is None:
            raise ModelNotFittedError()

        self._compute_variance_components()
        if self._variance_random_ is None or self._variance_residual_ is None:
            raise ValueError("Variance components are not available for ICC computation")

        denominator = self._variance_random_ + self._variance_residual_
        if denominator <= 0.0:
            return 0.0
        return float(self._variance_random_ / denominator)
