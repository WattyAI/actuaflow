from __future__ import annotations

from typing import Any, Dict, Generic, Optional, Protocol, TypeVar

import numpy as np
import pandas as pd

T = TypeVar("T", bound="BaseGLM")


class ModelResult(Generic[T]):
    coefficients: Dict[str, float]
    std_errors: Dict[str, float]
    p_values: Dict[str, float]
    confidence_intervals: Dict[str, tuple[float, float]]
    aic: float
    bic: float
    deviance: float
    null_deviance: float
    dispersion: float
    predictions: np.ndarray
    residuals: np.ndarray
    fitted_values: np.ndarray
    n_obs: int
    converged: bool
    model: Optional[T]
    _backend_result: Any


class BaseGLM(Protocol):
    family: str
    link: str

    def __init__(self, family: str = ..., link: str = ..., max_iterations: int = ...) -> None: ...
    def fit(self, data: pd.DataFrame, formula: str, **kwargs: Any) -> BaseGLM: ...
    def predict(self, new_data: Optional[pd.DataFrame] = None) -> np.ndarray: ...
    def summary(self) -> Dict[str, Any]: ...
    @property
    def fitted_(self) -> bool: ...


class FrequencyGLM(BaseGLM, Protocol):
    def __init__(self, family: str = ..., link: str = ..., max_iterations: int = ...) -> None: ...


class SeverityGLM(BaseGLM, Protocol):
    def __init__(self, family: str = ..., link: str = ..., max_iterations: int = ...) -> None: ...
    def fit(self, data: pd.DataFrame, formula: str, offset: Optional[str] = None, weights: Optional[str] = None, response_threshold: Optional[float] = None, **kwargs: Any) -> SeverityGLM: ...
