"""
Zero Inflated GLM Module

Provides ZeroInflatedPoisson model with EM algorithm and prediction support.

Author: Michael Watson
License: MPL-2.0
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.stats import poisson, norm
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP

from actuaflow.glm.models import BaseGLM
from actuaflow.exceptions import (
    EmptyDataError,
    InvalidDataTypeError,
    InvalidFormulaError,
    MissingColumnError,
    ModelFitError,
    ModelNotFittedError,
    InvalidValueError,
    InvalidPredictionTypeError,
)


class ZeroInflatedPoisson(BaseGLM):
    """
    Zero-Inflated Poisson model using EM algorithm.

    Parameters
    ----------
    max_iterations : int
        Maximum EM iterations.
    tol : float
        Convergence tolerance.

    Attributes
    ----------
    fitted_ : bool
        Whether the model has been fitted.
    """

    def __init__(self, max_iterations: int = 100, tol: float = 1e-6):
        super().__init__(family='poisson', link='log', max_iterations=max_iterations)
        self.inflation_params_ = None
        self.count_result_ = None
        self.inflation_result_ = None
        self._fitted = False
        self._count_formula = None
        self._inflation_formula = None
        self._offset = None
        self._data = None
        self._last_loglik = -np.inf

    def fit(
        self,
        data: pd.DataFrame,
        count_formula: str,
        inflation_formula: str = '1',
        offset: str = None,
        max_iter: int = None,
        tol: float = None,
    ) -> "ZeroInflatedPoisson":
        """Fit zero-inflated Poisson with EM algorithm.

        Parameters
        ----------
        data : pd.DataFrame
            Input data containing response and predictors.
        count_formula : str
            R-style formula for count component (e.g. 'y ~ x1 + x2').
        inflation_formula : str, default '1'
            Right-hand side formula for zero-inflation model (e.g. 'x1 + x2').
            It is interpreted as the RHS of a glm formula with logit link.
        offset : str, optional
            Column name with exposure offset values.
        max_iter : int, optional
            Maximum EM iterations (default from model initialization).
        tol : float, optional
            Convergence tolerance for log-likelihood improvement.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If negative offset values appear.
        ModelFitError
            If fitting does not converge.
        """
        if not isinstance(data, pd.DataFrame):
            raise InvalidDataTypeError("data must be pandas DataFrame")

        if len(data) == 0:
            raise EmptyDataError("data is empty")

        self._validate_formula(count_formula, data)
        # inflation_formula is RHS only; no response to validate separately

        if offset is not None:
            if offset not in data.columns:
                raise MissingColumnError(column=offset, available_columns=data.columns.tolist())
            if (data[offset] <= 0).any():
                raise InvalidValueError(column=offset, constraint="Offset must be strictly positive")

        self._data = data.copy()
        self._count_formula = count_formula
        self._inflation_formula = inflation_formula
        self._offset = offset
        self._fitted = False

        if max_iter is None:
            max_iter = self.max_iterations
        if tol is None:
            tol = self.max_iterations * 0 + 1e-6

        # Build initial estimates
        y_col = count_formula.split('~')[0].strip()
        y = self._data[y_col].astype(float)

        # Initial count model: Poisson using all data
        count_model = smf.glm(
            formula=count_formula,
            data=self._data,
            family=sm.families.Poisson(),
            offset=np.log(self._data[offset].clip(lower=1e-10)) if offset else None,
        )
        count_result = count_model.fit(disp=False)

        self._data['_mu'] = np.maximum(count_result.predict(self._data, linear=False, offset=np.log(self._data[offset].clip(lower=1e-10))) if offset else count_result.predict(self._data), 1e-10)

        # Initialize inflation probability using sample zero share
        zero_share = float((y == 0).mean())
        self._data['_pi'] = np.clip(zero_share * 0.75 + 0.05, 0.01, 0.99)

        loglik_old = -np.inf

        for iteration in range(max_iter):
            mu = self._data['_mu'].values
            pi = self._data['_pi'].values

            # E-step: expected non-structural weights
            zero_mask = y.values == 0
            p_zero = pi + (1 - pi) * np.exp(-mu)
            p_nonstruct_zero = (1 - pi) * np.exp(-mu) / np.clip(p_zero, 1e-16, None)
            w = np.ones_like(y.values, dtype=float)
            w[zero_mask] = p_nonstruct_zero[zero_mask]

            # M-step: count component
            count_model = smf.glm(
                formula=count_formula,
                data=self._data,
                family=sm.families.Poisson(),
                freq_weights=w,
                offset=np.log(self._data[offset].clip(lower=1e-10)) if offset else None,
            )
            count_result = count_model.fit(disp=False)

            # Update mu
            mu = np.maximum(count_result.predict(self._data, offset=np.log(self._data[offset].clip(lower=1e-10))) if offset else count_result.predict(self._data), 1e-10)
            self._data['_mu'] = mu

            # M-step: inflation component
            self._data['_structural'] = np.where(zero_mask, 1 - p_nonstruct_zero, 0.0)
            inflation_formula_full = f"_structural ~ {inflation_formula}"
            inflation_model = smf.glm(
                formula=inflation_formula_full,
                data=self._data,
                family=sm.families.Binomial(),
            )
            inflation_result = inflation_model.fit(disp=False)
            pi = np.clip(inflation_result.predict(self._data), 1e-6, 1 - 1e-6)
            self._data['_pi'] = pi

            # compute log-likelihood
            p_zero = pi + (1 - pi) * np.exp(-mu)
            p_nonzero = (1 - pi) * poisson.pmf(y.values, mu)
            p_obs = np.where(zero_mask, p_zero, p_nonzero)
            log_lik = np.sum(np.log(np.clip(p_obs, 1e-16, None)))

            if abs(log_lik - loglik_old) < tol:
                break

            loglik_old = log_lik

        else:
            raise ModelFitError("EM algorithm did not converge within max_iter")

        # Save fit results
        self.count_result_ = count_result
        self.inflation_result_ = inflation_result
        self.inflation_params_ = dict(inflation_result.params)
        self._fitted = True

        # expose result_.params for compatibility
        self._backend_result = count_result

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
        if not self._fitted or self.count_result_ is None:
            raise ModelNotFittedError("Model must be fitted first")
        return self.count_result_

    def predict(self, newdata: pd.DataFrame = None, which: str = 'mean'):
        """Predict mean, count component, or zero probability."""
        if not self._fitted:
            raise ModelNotFittedError("Model must be fitted first")

        if newdata is None:
            data = self._data
        else:
            data = newdata.copy()

        offset = self._offset

        if offset is not None:
            offset_vals = np.log(data[offset].clip(lower=1e-10))
        else:
            offset_vals = None

        # Count mean (mu) prediction
        if hasattr(self.count_result_.model, 'freq_weights') or 'family' in dir(self.count_result_.model):
            # Base GLM-based count component
            mu = np.maximum(
                self.count_result_.predict(data, offset=offset_vals) if offset is not None
                else self.count_result_.predict(data),
                1e-10,
            )
        else:
            # ZeroInflatedNegativeBinomial predictor expects explicit exog
            from patsy import dmatrices
            _, X = dmatrices(self._count_formula, data=data, return_type='dataframe')
            mu = np.maximum(
                self.count_result_.predict(exog=np.asarray(X), offset=offset_vals),
                1e-10,
            )

        # inflation predictions
        if self._inflation_formula.strip() == '1':
            infl_pred = np.full(len(data), float(np.mean(self._data['_pi'])))
        else:
            infl_model = self.inflation_result_
            infl_pred = np.clip(infl_model.predict(data), 1e-6, 1 - 1e-6)

        zero_prob = infl_pred + (1 - infl_pred) * np.exp(-mu)
        count_mean = (1 - infl_pred) * mu

        if which == 'mean':
            return count_mean
        if which == 'count':
            return count_mean
        if which == 'zero_prob':
            return zero_prob

        raise InvalidPredictionTypeError(
            f"which must be one of ['mean', 'count', 'zero_prob'], got {which}"
        )

    def vuong_test(self, data: pd.DataFrame) -> dict:
        """Perform Vuong test vs standard poisson model."""
        if not self._fitted:
            raise ModelNotFittedError("Model must be fitted first")

        y_col = self._count_formula.split('~')[0].strip()
        y = data[y_col].astype(float).values

        offset = self._offset
        poisson_model = smf.glm(
            formula=self._count_formula,
            data=data,
            family=sm.families.Poisson(),
            offset=np.log(data[offset].clip(lower=1e-10)) if offset else None,
        ).fit(disp=False)

        mu_poi = np.maximum(poisson_model.predict(data, offset=np.log(data[offset].clip(lower=1e-10))) if offset else poisson_model.predict(data), 1e-10)
        mu_zi = np.maximum(self.count_result_.predict(data, offset=np.log(data[offset].clip(lower=1e-10))) if offset else self.count_result_.predict(data), 1e-10)
        pi = np.clip(self.inflation_result_.predict(data), 1e-6, 1 - 1e-6)

        p_zi = np.where(y == 0, pi + (1 - pi) * np.exp(-mu_zi), (1 - pi) * poisson.pmf(y, mu_zi))
        p_poi = poisson.pmf(y, mu_poi)

        lr = np.log(np.clip(p_zi / np.clip(p_poi, 1e-16, None), 1e-16, None))
        mean_lr = np.mean(lr)
        sd_lr = np.std(lr, ddof=1)

        V = np.sqrt(len(y)) * mean_lr / (sd_lr + 1e-16)
        p_value = 2 * (1 - norm.cdf(abs(V)))
        preferred = 'zero_inflated' if V > 0 else 'poisson'

        return {'V_stat': float(V), 'p_value': float(p_value), 'preferred': preferred}

    def diagnostics(self) -> dict:
        """Return model diagnostics including structural zero percentage and Vuong V."""
        if not self._fitted:
            raise ModelNotFittedError("Model must be fitted first")

        y_col = self._count_formula.split('~')[0].strip()
        y = self._data[y_col].values
        pi = np.clip(self._data['_pi'], 0, 1)

        structural_probs = np.where(y == 0, pi, 0.0)
        pct_structural_zeros = float(np.mean(structural_probs) * 100)

        vt = self.vuong_test(self._data)

        diagnostics = {
            'pct_structural_zeros': pct_structural_zeros,
            'vuong_V': vt['V_stat'],
            'vuong_pvalue': vt['p_value'],
            'preferred_model': vt['preferred'],
        }
        return diagnostics


class ZeroInflatedNegativeBinomial(ZeroInflatedPoisson):
    """Zero-Inflated Negative Binomial (NB2) model."""

    def fit(
        self,
        data: pd.DataFrame,
        count_formula: str,
        inflation_formula: str = '1',
        offset: str = None,
        max_iter: int = None,
        tol: float = None,
    ) -> "ZeroInflatedNegativeBinomial":
        """Fit zero-inflated negative binomial model.

        Overrides count component with NB2.
        """
        # Start with the parent's EM to get pi estimates before NB refinement
        super().fit(data, count_formula, inflation_formula, offset, max_iter, tol)

        # re-estimate using statsmodels ZeroInflatedNegativeBinomialP for alpha
        from patsy import dmatrices

        y_col = count_formula.split('~')[0].strip()
        y, X = dmatrices(count_formula, data=data, return_type='dataframe')
        _, Z = dmatrices(f"{y_col} ~ {inflation_formula}", data=data, return_type='dataframe')

        zinb_model = ZeroInflatedNegativeBinomialP(
            endog=np.asarray(y).ravel(),
            exog=np.asarray(X),
            exog_infl=np.asarray(Z),
            inflation='logit',
        )
        zinb_res = zinb_model.fit(disp=False)

        self.count_result_ = zinb_res
        self.inflation_result_ = zinb_res
        if isinstance(zinb_res.params, np.ndarray):
            self.inflation_params_ = {'params': zinb_res.params.tolist()}
        else:
            self.inflation_params_ = zinb_res.params.to_dict() if hasattr(zinb_res.params, 'to_dict') else dict(zinb_res.params)
        self._fitted = True

        return self
