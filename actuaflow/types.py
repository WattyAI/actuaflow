"""
Type definitions and shared protocols for ActuaFlow models.

Defines typed dicts and protocols used throughout the package.

Author: Michael Watson
License: MPL-2.0
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any, Dict, Optional, Protocol, TypedDict, TypeVar, runtime_checkable

import numpy as np
import pandas as pd


class DiagnosticsResult(TypedDict):
    """Standardized diagnostics result dictionary."""
    aic: float
    bic: float
    deviance: float
    converged: bool
    dispersion: float
    n_obs: int
    df_model: int
    df_resid: int


class ModelMetadata(TypedDict):
    """Model metadata for tracking catalog entries."""
    name: str
    tag: str
    timestamp: str
    reason: str
    family: str
    link: str
    formula: str
    aic: float
    bic: float
    n_obs: int


@runtime_checkable
class Fittable(Protocol):
    """Protocol for objects that can be fitted."""

    def fit(self, data: pd.DataFrame, formula: str, **kwargs: Any) -> "Fittable":
        ...


@runtime_checkable
class Predictable(Protocol):
    """Protocol for objects that can predict."""

    def predict(self, newdata: Optional[pd.DataFrame] = None) -> np.ndarray:
        ...


T = TypeVar("T", bound="BaseGLM")
