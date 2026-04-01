"""
Limited Fluctuation Credibility Module

Provides utilities for limited fluctuation credibility calculations and blending.

Author: Michael Watson
License: MPL-2.0
"""

import numpy as np
from scipy.stats import norm


class LimitedFluctuationCredibility:
    """Implement limited fluctuation credibility as per classical actuarial practice.

    Methods:
        full_credibility_standard(cv_severity=None, p=0.95, r=0.1) -> int
        credibility(n_claims, cv_severity=None, p=0.95, r=0.1) -> float
        blend(experience_rate, n_claims, manual_rate, cv_severity=None, p=0.95, r=0.1) -> float
    """

    @staticmethod
    def full_credibility_standard(cv_severity: float = None, p: float = 0.95, r: float = 0.1) -> int:
        """Compute full credibility n* under limited fluctuation.

        Formula:
            n* = (z / r)^2 * (1 + cv^2)
            z = norm.ppf((1 + p) / 2)

        Parameters:
            cv_severity: coefficient of variation for severity; defaults to 1.0 when None.
            p: probability level for confidence (e.g. 0.95).
            r: relative error tolerance (e.g. 0.1 for 10%).

        Returns:
            n* rounded up to nearest integer.

        Raises:
            ValueError: if cv_severity is negative.
        """
        if cv_severity is None:
            cv_severity = 1.0
        if cv_severity < 0:
            raise ValueError("cv_severity must be non-negative")

        z = norm.ppf((1 + p) / 2)
        n_star = (z / r) ** 2 * (1 + cv_severity ** 2)
        return int(np.ceil(n_star))

    @staticmethod
    def credibility(n_claims: float, cv_severity: float = None, p: float = 0.95, r: float = 0.1) -> float:
        """Compute credibility factor z for observed claim count(s).

        Formula:
            z = min(sqrt(n_claims / n*), 1)

        Parameters:
            n_claims: observed number of claims/exposure units.
            cv_severity: coefficient of variation for severity; passed to n* calc.
            p: probability level for full credibility.
            r: relative precision for full credibility.

        Returns:
            Credibility factor between 0 and 1.
        """
        n_star = LimitedFluctuationCredibility.full_credibility_standard(cv_severity=cv_severity, p=p, r=r)
        if n_star <= 0:
            return 0.0

        z = np.sqrt(n_claims / n_star)
        return float(np.clip(z, 0.0, 1.0))

    @staticmethod
    def blend(experience_rate, n_claims, manual_rate, cv_severity: float = None, p: float = 0.95, r: float = 0.1):
        """Blend an experience rate with a manual rate using limited fluctuation credibility.

        Parameters:
            experience_rate: experience-based rate (scalar or numpy/pandas array-like).
            n_claims: exposure count used for credibility determination.
            manual_rate: manual/base rate for complement of credibility.
            cv_severity: coefficient of variation for severity (optional).
            p: probability for full credibility (default 0.95).
            r: relative error tolerance for full credibility (default 0.1).

        Returns:
            Blended rate: z * experience_rate + (1 - z) * manual_rate.
        """
        z = LimitedFluctuationCredibility.credibility(n_claims, cv_severity=cv_severity, p=p, r=r)

        if isinstance(experience_rate, (np.ndarray, list)):
            # convert lists to numpy arrays for vectorized operations
            experience_rate = np.asarray(experience_rate)

        if hasattr(z, "__len__") and not np.isscalar(z):
            return z * experience_rate + (1 - z) * manual_rate

        # scalar blending
        return float(z) * float(experience_rate) + (1 - float(z)) * float(manual_rate)

