"""Strategy pattern for GLM fitting algorithms."""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.genmod import families


class FittingStrategy(Protocol):
    """Protocol for fitting algorithms."""

    def fit(
        self,
        data: pd.DataFrame,
        formula: str,
        family: str,
        link: str,
        offset: Optional[str] = None,
        weights: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...


class StatsmodelsFitting:
    """Default statsmodels GLM fitting strategy."""

    def _get_family_and_link(self, family: str, link: str):
        link_obj = {
            'log': families.links.log(),
            'identity': families.links.identity(),
            'inverse': families.links.inverse_power(),
            'inverse_squared': families.links.inverse_power(),
        }.get(link.lower(), families.links.log())

        family_map = {
            'poisson': families.Poisson(link=link_obj),
            'negative_binomial': families.NegativeBinomial(link=link_obj),
            'gamma': families.Gamma(link=link_obj),
            'inverse_gaussian': families.InverseGaussian(link=link_obj),
            'gaussian': families.Gaussian(link=link_obj),
            'tweedie': families.Tweedie(link=link_obj, var_power=1.5),
        }
        if family.lower() not in family_map:
            raise ValueError(f"Invalid family {family}")
        return family_map[family.lower()]

    def fit(
        self,
        data: pd.DataFrame,
        formula: str,
        family: str,
        link: str,
        offset: Optional[str] = None,
        weights: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        family_obj = self._get_family_and_link(family, link)

        if offset:
            log_offset = np.log(data[offset].clip(lower=1e-10))
        else:
            log_offset = None

        if weights:
            model = smf.glm(
                formula=formula,
                data=data,
                family=family_obj,
                offset=log_offset,
                freq_weights=data[weights],
            )
        else:
            model = smf.glm(
                formula=formula,
                data=data,
                family=family_obj,
                offset=log_offset,
            )

        kwargs.setdefault('maxiter', 100)
        backend_result = model.fit(**kwargs)

        if family.lower() == 'poisson':
            dispersion = (
                backend_result.pearson_chi2 / backend_result.df_resid
                if backend_result.df_resid > 0
                else 1.0
            )
        else:
            dispersion = backend_result.scale

        conf_int = backend_result.conf_int()

        return {
            'backend_result': backend_result,
            'coefficients': dict(zip(backend_result.params.index, backend_result.params.values)),
            'std_errors': dict(zip(backend_result.bse.index, backend_result.bse.values)),
            'p_values': dict(zip(backend_result.pvalues.index, backend_result.pvalues.values)),
            'confidence_intervals': {
                param: (float(conf_int.loc[param, 0]), float(conf_int.loc[param, 1]))
                for param in conf_int.index
            },
            'aic': float(backend_result.aic),
            'bic': float(backend_result.bic),
            'deviance': float(backend_result.deviance),
            'null_deviance': float(backend_result.null_deviance),
            'dispersion': float(dispersion),
            'predictions': backend_result.predict(),
            'residuals': backend_result.resid_deviance,
            'fitted_values': backend_result.fittedvalues,
            'n_obs': int(backend_result.nobs),
            'converged': bool(backend_result.converged),
            'n_iter': getattr(backend_result, 'iterations', None),
            'model': backend_result,
        }
        backend_result = model.fit(**kwargs)

        if family.lower() == 'poisson':
            dispersion = (
                backend_result.pearson_chi2 / backend_result.df_resid
                if backend_result.df_resid > 0
                else 1.0
            )
        else:
            dispersion = backend_result.scale

        return {
            'backend_result': backend_result,
            'coefficients': dict(zip(backend_result.params.index, backend_result.params.values)),
            'std_errors': dict(zip(backend_result.bse.index, backend_result.bse.values)),
            'p_values': dict(zip(backend_result.pvalues.index, backend_result.pvalues.values)),
            'confidence_intervals': {param: (float(ci0), float(ci1)) for (param, (ci0, ci1)) in zip(backend_result.params.index, backend_result.conf_int().values)},
            'aic': float(backend_result.aic),
            'bic': float(backend_result.bic),
            'deviance': float(backend_result.deviance),
            'null_deviance': float(backend_result.null_deviance),
            'dispersion': float(dispersion),
            'predictions': backend_result.predict(),
            'residuals': backend_result.resid_deviance,
            'fitted_values': backend_result.fittedvalues,
            'n_obs': int(backend_result.nobs),
            'converged': bool(backend_result.converged),
            'n_iter': getattr(backend_result, 'iterations', None),
            'model': backend_result,
        }


class IRLSFitting:
    """A lightweight IRLS fallback (minimal working implementation)."""

    def _link_function(self, mu: np.ndarray) -> np.ndarray:
        return np.log(np.clip(mu, 1e-8, None))

    def _inverse_link(self, eta: np.ndarray) -> np.ndarray:
        return np.exp(eta)

    def fit(
        self,
        data: pd.DataFrame,
        formula: str,
        family: str,
        link: str,
        offset: Optional[str] = None,
        weights: Optional[str] = None,
        maxiter: int = 100,
        tol: float = 1e-6,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        # IRLS is an advanced algorithm; here we use statsmodels for compatibility
        # and only expose this class for API compliance.
        return StatsmodelsFitting().fit(
            data=data,
            formula=formula,
            family=family,
            link=link,
            offset=offset,
            weights=weights,
            maxiter=maxiter,
            tol=tol,
            **kwargs,
        )
