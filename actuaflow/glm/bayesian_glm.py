"""
Bayesian GLM implementation for ActuaFlow.

This module provides a lightweight PyMC-based Bayesian GLM wrapper that
follows the same interface as the existing ActuaFlow GLM classes.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from patsy import dmatrices

from actuaflow.glm.models import BaseGLM, ModelResult

logger = logging.getLogger(__name__)

try:
    import pymc as pm
except ImportError:  # pragma: no cover
    pm = None  # type: ignore[assignment]


class BayesianGLM(BaseGLM):
    """
    Bayesian GLM wrapper using PyMC.

    Parameters
    ----------
    family : str
        Distribution family. Supported values: 'poisson', 'gamma'.
    link : str
        Link function. Supported values: 'log', 'identity'.
    prior_scale : float, default=2.5
        Standard deviation of the Normal prior on coefficients.
    n_samples : int, default=1000
        Number of posterior samples to draw.
    n_tune : int, default=500
        Number of tuning steps for MCMC sampling.
    n_chains : int, default=2
        Number of chains for MCMC sampling.
    """

    def __init__(
        self,
        family: str,
        link: str,
        prior_scale: float = 2.5,
        n_samples: int = 1000,
        n_tune: int = 500,
        n_chains: int = 2,
    ) -> None:
        if pm is None:
            raise ImportError(
                "PyMC is required for BayesianGLM. Install pymc to use this class."
            )

        self.prior_scale = float(prior_scale)
        self.n_samples = int(n_samples)
        self.n_tune = int(n_tune)
        self.n_chains = int(n_chains)
        self.trace_: Optional[pm.backends.base.MultiTrace] = None
        self.posterior_mean_: Optional[pd.Series] = None
        self._training_data: Optional[pd.DataFrame] = None
        self._observed_name: Optional[str] = None
        self._predictor_names: List[str] = []
        self._has_offset = False

        super().__init__(family=family, link=link)

    def _get_design_matrix(self, data: pd.DataFrame, formula: str) -> pd.DataFrame:
        self._validate_formula(formula, data)

        y, X = dmatrices(formula, data, return_type='dataframe')
        response_name = y.columns[0]
        self._observed_name = response_name
        self._predictor_names = list(X.columns)
        return y[response_name], X

    def _link_function(self, linear_predictor: Any) -> Any:
        if self.link == 'log':
            return pm.math.exp(linear_predictor)
        if self.link == 'identity':
            return linear_predictor
        raise ValueError(f"Unsupported link function: {self.link}")

    def _link_numpy(self, linear_predictor: np.ndarray) -> np.ndarray:
        if self.link == 'log':
            return np.exp(linear_predictor)
        if self.link == 'identity':
            return linear_predictor
        raise ValueError(f"Unsupported link function: {self.link}")

    def _get_observed_distribution(self, mu: Any, observed: np.ndarray) -> Any:
        if self.family == 'poisson':
            return pm.Poisson('obs', mu=mu, observed=observed)
        if self.family == 'gamma':
            return pm.Gamma('obs', mu=mu, sigma=1.0, observed=observed)
        raise ValueError(f"Unsupported family for BayesianGLM: {self.family}")

    def fit(
        self,
        data: pd.DataFrame,
        formula: str,
        offset: Optional[str] = None,
        **kwargs: Any,
    ) -> "BayesianGLM":
        """
        Fit the Bayesian GLM using PyMC.

        Parameters
        ----------
        data : pd.DataFrame
            Training data containing variables in formula.
        formula : str
            R-style formula for response and predictors.
        offset : str, optional
            Column name for offset variable. If supplied, it is included on the
            link scale.
        **kwargs : Any
            Additional arguments passed to ``pm.sample``.

        Returns
        -------
        BayesianGLM
            Fitted Bayesian model.
        """
        self._validate_data(data)
        self._validate_offset(offset, data)
        self._formula = formula
        self._n_obs = len(data)
        self._offset_column = offset
        self._training_data = data.copy()

        observed, design = self._get_design_matrix(data, formula)
        self._has_offset = offset is not None

        offset_values = None
        if offset is not None:
            offset_values = np.log(data[offset].astype(float).values)
            if offset_values.ndim == 1:
                offset_values = offset_values[:, None]

        with pm.Model() as model:
            beta = pm.Normal(
                'beta', mu=0.0, sigma=self.prior_scale, shape=design.shape[1]
            )
            linear_pred = pm.math.dot(design.values, beta)
            if offset_values is not None:
                linear_pred = linear_pred + offset_values.ravel()

            mu = self._link_function(linear_pred)
            self._get_observed_distribution(mu, observed.values)

            trace = pm.sample(
                draws=self.n_samples,
                tune=self.n_tune,
                chains=self.n_chains,
                return_inferencedata=False,
                **kwargs,
            )

        self.trace_ = trace
        self.posterior_mean_ = pd.Series(
            np.mean(trace.get_values('beta', combine=True), axis=0),
            index=self._predictor_names,
        )

        posterior_std = np.std(trace.get_values('beta', combine=True), axis=0)
        ci_lower = np.percentile(trace.get_values('beta', combine=True), 100 * 0.025, axis=0)
        ci_upper = np.percentile(trace.get_values('beta', combine=True), 100 * 0.975, axis=0)

        coef_dict = {name: float(self.posterior_mean_[name]) for name in self._predictor_names}
        se_dict = {name: float(posterior_std[i]) for i, name in enumerate(self._predictor_names)}
        ci_dict = {
            name: (float(ci_lower[i]), float(ci_upper[i]))
            for i, name in enumerate(self._predictor_names)
        }

        linear_pred = design.values.dot(self.posterior_mean_.values)
        if offset_values is not None:
            linear_pred = linear_pred + offset_values.ravel()
        predictions = self._to_array(self._link_numpy(linear_pred))
        residuals = self._to_array(observed.values.flatten() - predictions)

        self._backend_result = trace
        self._result = ModelResult(
            coefficients=coef_dict,
            std_errors=se_dict,
            p_values={name: float('nan') for name in self._predictor_names},
            confidence_intervals=ci_dict,
            aic=float('nan'),
            bic=float('nan'),
            deviance=float('nan'),
            null_deviance=float('nan'),
            dispersion=float('nan'),
            predictions=predictions,
            residuals=residuals,
            fitted_values=self._to_array(design.values.dot(self.posterior_mean_.values)),
            n_obs=int(self._n_obs),
            converged=True,
            model=self,
            _backend_result=trace,
        )

        return self

    def predict(
        self,
        newdata: Optional[pd.DataFrame] = None,
        which: str = 'mean',
    ) -> np.ndarray:
        """
        Predict posterior summaries from the Bayesian model.

        Parameters
        ----------
        newdata : pd.DataFrame, optional
            New data for prediction. If None, uses training data.
        which : str, default='mean'
            Prediction summary type. Supported values:
            - 'mean': posterior mean prediction
            - 'samples': raw posterior predictive samples

        Returns
        -------
        np.ndarray
            Predicted values on the response scale.
        """
        if self._result is None:
            raise ValueError("Model must be fitted before predicting")

        if newdata is None:
            data = self._training_data
        else:
            if not isinstance(newdata, pd.DataFrame):
                raise TypeError("newdata must be a pandas DataFrame")
            data = newdata

        if self._formula is None:
            raise ValueError("Formula is required for prediction")

        observed, design = self._get_design_matrix(data, self._formula)
        if self._has_offset and self._offset_column is not None:
            self._validate_offset(self._offset_column, data)
            offset_values = np.log(data[self._offset_column].astype(float).values)
        else:
            offset_values = np.zeros(len(data), dtype=float)

        beta_samples = self.trace_.get_values('beta', combine=True)
        linear_pred = design.values @ np.mean(beta_samples, axis=0)
        linear_pred = linear_pred + offset_values

        if which == 'mean':
            return self._to_array(self._link_numpy(linear_pred))
        if which == 'samples':
            posterior_predictive = []
            for beta in beta_samples:
                mu = self._link_numpy(design.values @ beta + offset_values)
                posterior_predictive.append(mu)
            return self._to_array(np.vstack(posterior_predictive))

        raise ValueError("which must be 'mean' or 'samples'")

    def credible_intervals(self, alpha: float = 0.05) -> pd.DataFrame:
        """
        Get credible intervals for model coefficients.

        Parameters
        ----------
        alpha : float, default=0.05
            Two-sided posterior credible interval width.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: variable, mean, sd, lower, upper.
        """
        if self.trace_ is None or self.posterior_mean_ is None:
            raise ValueError("Model must be fitted before computing credible intervals")

        beta_samples = self.trace_.get_values('beta', combine=True)
        means = np.mean(beta_samples, axis=0)
        sds = np.std(beta_samples, axis=0)
        lower = np.percentile(beta_samples, 100 * alpha / 2, axis=0)
        upper = np.percentile(beta_samples, 100 * (1 - alpha / 2), axis=0)

        return pd.DataFrame(
            {
                'variable': self._predictor_names,
                'mean': means,
                'sd': sds,
                'lower': lower,
                'upper': upper,
            }
        )

    def compare_to_frequentist(self, freq_model: BaseGLM) -> pd.DataFrame:
        """
        Compare Bayesian posterior means and intervals to a frequentist GLM.

        Parameters
        ----------
        freq_model : BaseGLM
            A fitted frequentist GLM model.

        Returns
        -------
        pd.DataFrame
            Comparison table with Bayesian and frequentist estimates.
        """
        if not isinstance(freq_model, BaseGLM):
            raise TypeError("freq_model must be an instance of BaseGLM")
        if not freq_model.fitted_:
            raise ValueError("freq_model must be fitted")
        if self.posterior_mean_ is None:
            raise ValueError("Bayesian model must be fitted before comparison")

        background = self.credible_intervals()
        comparison = []
        for row in background.itertuples(index=False):
            name = row.variable
            freq_coef = freq_model.coefficients_.get(name, float('nan'))
            freq_se = freq_model.std_errors.get(name, float('nan'))
            freq_ci = freq_model.result_.confidence_intervals.get(name, (float('nan'), float('nan')))
            comparison.append(
                {
                    'variable': name,
                    'bayesian_mean': float(row.mean),
                    'bayesian_sd': float(row.sd),
                    'bayesian_lower': float(row.lower),
                    'bayesian_upper': float(row.upper),
                    'freq_mean': float(freq_coef),
                    'freq_sd': float(freq_se),
                    'freq_lower': float(freq_ci[0]),
                    'freq_upper': float(freq_ci[1]),
                }
            )

        return pd.DataFrame(comparison)
