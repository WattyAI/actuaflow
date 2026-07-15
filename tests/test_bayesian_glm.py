import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from typing import Any

import actuaflow.glm.bayesian_glm as bayes_module
from actuaflow.glm.bayesian_glm import BayesianGLM
from actuaflow.glm.models import BaseGLM, ModelResult


class FakeTrace:
    def __init__(self, beta_samples: np.ndarray):
        self._beta_samples = beta_samples

    def get_values(self, name: str, combine: bool = True) -> np.ndarray:
        if name != 'beta':
            raise ValueError(f"Unexpected trace variable: {name}")
        return self._beta_samples


class FakePM:
    def __init__(self, beta_shape: int, draws: int, chains: int):
        self.backends = SimpleNamespace(base=SimpleNamespace())
        self.math = SimpleNamespace(dot=np.dot, exp=np.exp)
        self._beta_shape = beta_shape
        self._draws = draws
        self._chains = chains

    class ModelContext:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    def Model(self):
        return self.ModelContext()

    def Normal(self, name: str, mu: float, sigma: float, shape: int):
        return np.full(shape, 0.1, dtype=float)

    def Poisson(self, name: str, mu: np.ndarray, observed: np.ndarray):
        return None

    def Gamma(self, name: str, mu: np.ndarray, sigma: float, observed: np.ndarray):
        return None

    def sample(self, draws: int, tune: int, chains: int, return_inferencedata: bool = False, **kwargs: Any):
        total_samples = draws * chains
        beta_samples = np.full((total_samples, self._beta_shape), 0.1, dtype=float)
        return FakeTrace(beta_samples)


@pytest.fixture
def sample_data():
    np.random.seed(0)
    return pd.DataFrame({
        'y': np.random.poisson(1.5, size=20),
        'x': np.random.normal(size=20),
    })


@pytest.fixture
def fake_pymc(monkeypatch):
    module = SimpleNamespace()
    module.backends = SimpleNamespace(base=SimpleNamespace())
    module.math = SimpleNamespace(dot=np.dot, exp=np.exp)

    def Model():
        class ModelContext:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return False

        return ModelContext()

    def Normal(name, mu, sigma, shape):
        return np.full(shape, 0.1, dtype=float)

    def Poisson(name, mu, observed):
        return None

    def Gamma(name, mu, sigma, observed):
        return None

    def sample(draws, tune, chains, return_inferencedata=False, **kwargs):
        total = draws * chains
        dummy_shape = 2
        trace = FakeTrace(np.full((total, dummy_shape), 0.1, dtype=float))
        return trace

    module.Model = Model
    module.Normal = Normal
    module.Poisson = Poisson
    module.Gamma = Gamma
    module.sample = sample

    monkeypatch.setattr(bayes_module, 'pm', module)
    return module


def test_bayesianglm_init_requires_pymc(monkeypatch):
    monkeypatch.setattr(bayes_module, 'pm', None)
    with pytest.raises(ImportError, match="PyMC is required"):
        BayesianGLM(family='poisson', link='log')


def test_bayesianglm_fit_and_predict_with_mocked_pymc(fake_pymc, sample_data):
    model = BayesianGLM(family='poisson', link='log', n_samples=5, n_tune=1, n_chains=1)
    fitted = model.fit(sample_data, 'y ~ x')

    assert fitted is model
    assert model.fitted_
    assert model.trace_ is not None
    assert model.posterior_mean_ is not None
    assert set(model.posterior_mean_.index) == set(model._predictor_names)

    preds = model.predict(which='mean')
    assert isinstance(preds, np.ndarray)
    assert preds.shape[0] == sample_data.shape[0]
    assert np.all(preds >= 0)

    sample_preds = model.predict(which='samples')
    assert isinstance(sample_preds, np.ndarray)
    assert sample_preds.shape[1] == sample_data.shape[0]

    ci = model.credible_intervals(alpha=0.1)
    assert list(ci.columns) == ['variable', 'mean', 'sd', 'lower', 'upper']
    assert ci.shape[0] == len(model._predictor_names)


def test_bayesianglm_compare_to_frequentist(fake_pymc, sample_data):
    model = BayesianGLM(family='poisson', link='log', n_samples=5, n_tune=1, n_chains=1)
    model.fit(sample_data, 'y ~ x')

    class DummyFreqModel(BaseGLM):
        def __init__(self, coefficients, std_errors, ci):
            super().__init__(family='poisson', link='log')
            self._coefficients = coefficients
            self._std_errors = std_errors
            self._result = ModelResult(
                coefficients=coefficients,
                std_errors=std_errors,
                p_values={name: float('nan') for name in coefficients},
                confidence_intervals=ci,
                aic=float('nan'),
                bic=float('nan'),
                deviance=float('nan'),
                null_deviance=float('nan'),
                dispersion=float('nan'),
                predictions=np.zeros(1),
                residuals=np.zeros(1),
                fitted_values=np.zeros(1),
                n_obs=1,
                converged=True,
                model=self,
                _backend_result=None,
            )

        @property
        def coefficients_(self):
            return self._coefficients

        @property
        def std_errors(self):
            return self._std_errors

        @property
        def result_(self):
            return self._result

    dummy = DummyFreqModel(
        coefficients={'Intercept': 0.0, 'x': 0.1},
        std_errors={'Intercept': 0.2, 'x': 0.3},
        ci={'Intercept': (-0.4, 0.4), 'x': (-0.5, 0.7)},
    )

    comparison = model.compare_to_frequentist(dummy)
    assert isinstance(comparison, pd.DataFrame)
    assert set(comparison.columns) == {
        'variable',
        'bayesian_mean',
        'bayesian_sd',
        'bayesian_lower',
        'bayesian_upper',
        'freq_mean',
        'freq_sd',
        'freq_lower',
        'freq_upper',
    }
    assert comparison.shape[0] == len(model._predictor_names)
