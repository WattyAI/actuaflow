"""Exposure Curve Modeling Tools

Provides an ExposureCurve class for fitting and applying exposure relativity
curves in insurance rating.

Author: Michael Watson
License: MPL-2.0
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import pandas as pd


class ExposureCurve:
    """Hold an exposure-relativity curve and help apply it to rate calculations."""

    def __init__(self, degree: int = 1):
        self.degree = degree
        self.coefficients: Optional[np.ndarray] = None
        self._baseline: Optional[float] = None
        self._fitted = False

    def fit(
        self,
        exposures: Union[pd.Series, np.ndarray, list],
        losses: Union[pd.Series, np.ndarray, list],
        degree: Optional[int] = None,
    ) -> ExposureCurve:
        """Fit a curve to historical exposures and losses per exposure.

        The fitted polynomial is built on (exposure, loss per exposure) data.
        The normalized exposure factor is 1.0 at the average curve value.
        """
        if degree is not None:
            self.degree = degree

        x = np.asarray(exposures, dtype=float)
        y = np.asarray(losses, dtype=float)

        if x.shape != y.shape:
            raise ValueError("exposures and losses must have the same shape")

        if np.any(x <= 0):
            raise ValueError("exposures must be positive")

        loss_ratio = y / x

        if len(x) < self.degree + 1:
            raise ValueError("Not enough data points to fit requested polynomial degree")

        self.coefficients = np.polyfit(x, loss_ratio, self.degree)
        self._baseline = float(np.mean(loss_ratio))

        if self._baseline <= 0:
            self._baseline = max(self._baseline, 1e-6)

        self._observed_x = x
        self._observed_y = loss_ratio

        self._fitted = True

        return self

    def exposure_factor(
        self,
        exposures: Union[pd.Series, np.ndarray, list, float],
    ) -> Union[pd.Series, np.ndarray, float]:
        """Return multiplicative exposure factor from the fitted curve."""
        if not self._fitted or self.coefficients is None:
            raise RuntimeError("ExposureCurve must be fitted before computing factors")

        x = np.asarray(exposures, dtype=float)
        raw_rate = np.polyval(self.coefficients, x)

        if np.any(raw_rate <= 0):
            # Safety to avoid negative indexes, clamp at small positive value
            raw_rate = np.maximum(raw_rate, 1e-6)

        factor = raw_rate / self._baseline

        if isinstance(exposures, pd.Series):
            return pd.Series(factor, index=exposures.index)

        if isinstance(exposures, (np.ndarray, list)):
            return np.asarray(factor)

        return float(np.asarray(factor))

    def adjust_exposure(
        self,
        exposures: Union[pd.Series, np.ndarray, list, float],
    ) -> Union[pd.Series, np.ndarray, float]:
        """Adjust raw exposures by the exposure factor curve."""
        factor = self.exposure_factor(exposures)

        if isinstance(exposures, (pd.Series, pd.DataFrame)):
            return exposures * factor

        return np.asarray(exposures, dtype=float) * np.asarray(factor, dtype=float)

    def predict(
        self,
        exposures: Union[pd.Series, np.ndarray, list, float],
    ) -> Union[pd.Series, np.ndarray, float]:
        """Alias for exposure_factor, provided for API clarity."""
        return self.exposure_factor(exposures)

    def plot_curve(
        self,
        exposures: Union[pd.Series, np.ndarray, list],
        num_points: int = 100,
        ax=None,
        **plot_kwargs,
    ):
        """Plot the fitted exposure curve over a range of exposures."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as err:
            raise ImportError("matplotlib is required for plotting exposure curves") from err

        if not self._fitted or self.coefficients is None:
            raise RuntimeError("ExposureCurve must be fitted before plotting")

        x_orig = np.asarray(exposures, dtype=float)
        x_min, x_max = np.min(x_orig), np.max(x_orig)

        x_plot = np.linspace(x_min, x_max, num_points)
        y_plot = np.polyval(self.coefficients, x_plot)

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 4))

        ax.plot(x_plot, y_plot, label='Fitted Curve', **plot_kwargs)
        ax.scatter(x_orig, self._observed_y if hasattr(self, '_observed_y') else np.zeros_like(x_orig),
                   color='grey', alpha=0.4, label='Data' if hasattr(self, '_observed_y') else 'Fitted')
        ax.set_xlabel('Exposure')
        ax.set_ylabel('Loss per Exposure')
        ax.legend()

        return ax

    def summary(self) -> dict:
        """Return model summary statistics."""
        if not self._fitted or self.coefficients is None:
            raise RuntimeError("ExposureCurve must be fitted before summary")

        return {
            'degree': self.degree,
            'coefficients': self.coefficients.tolist(),
            'baseline': self._baseline,
            'fitted': self._fitted,
        }
