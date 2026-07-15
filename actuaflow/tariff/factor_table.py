"""
Tariff factor table utilities.

Provides a compact representation of a rating factor table and methods to
apply factor relativities to data series.

Author: Michael Watson
License: MPL-2.0
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from actuaflow.exceptions import InvalidValueError


class FactorTable:
    """
    Rating factor table for tariff plans.

    Parameters
    ----------
    variable : str
        Name of the factor variable.
    factors : dict
        Mapping of factor levels to relativities.
    base_level : optional
        Optional base level for the factor.

    Attributes
    ----------
    variable : str
        Factor name.
    factors : dict
        Level-to-relativity mapping.
    base_level : str
        The base level for the factor.
    """

    def __init__(
        self,
        variable: str,
        factors: Dict[Any, float],
        base_level: Optional[Any] = None,
    ) -> None:
        if not variable or not isinstance(variable, str):
            raise InvalidValueError(
                column="variable",
                constraint="Factor variable must be a non-empty string",
            )
        if not isinstance(factors, dict) or not factors:
            raise InvalidValueError(
                column="factors",
                constraint="Factors must be a non-empty dictionary",
            )

        self.variable = variable
        self.factors: Dict[str, float] = {
            str(level): float(value) for level, value in factors.items()
        }
        if base_level is not None:
            self.base_level = str(base_level)
        else:
            self.base_level = next(iter(self.factors))

        if self.base_level not in self.factors:
            self.factors[self.base_level] = 1.0

    def apply(self, series: pd.Series) -> pd.Series:
        """
        Apply factor relativities to a pandas Series.

        Parameters
        ----------
        series : pd.Series
            Input factor levels.

        Returns
        -------
        pd.Series
            Relativity values for each level, with unknown levels set to 1.0.
        """
        return series.astype(str).map(self.factors).fillna(1.0).astype(float)

    def to_df(self) -> pd.DataFrame:
        """
        Convert the factor table into a DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns [variable, relativity].
        """
        return pd.DataFrame(
            {
                self.variable: list(self.factors.keys()),
                "relativity": list(self.factors.values()),
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize the factor table to a dictionary.

        Returns
        -------
        dict
            Dictionary containing variable name and factor relativities.
        """
        return {
            "variable": self.variable,
            "factors": dict(self.factors),
        }
