import numpy as np
from scipy.stats import norm


class LimitedFluctuationCredibility:
    @staticmethod
    def full_credibility_standard(cv_severity: float = None, p: float = 0.95, r: float = 0.1) -> int:
        if cv_severity is None:
            cv_severity = 1.0
        if cv_severity < 0:
            raise ValueError("cv_severity must be non-negative")

        z = norm.ppf((1 + p) / 2)
        n_star = (z / r) ** 2 * (1 + cv_severity ** 2)
        return int(np.ceil(n_star))

    @staticmethod
    def credibility(n_claims: float, cv_severity: float = None, p: float = 0.95, r: float = 0.1) -> float:
        n_star = LimitedFluctuationCredibility.full_credibility_standard(cv_severity=cv_severity, p=p, r=r)
        if n_star <= 0:
            return 0.0

        z = np.sqrt(n_claims / n_star)
        return float(np.clip(z, 0.0, 1.0))
