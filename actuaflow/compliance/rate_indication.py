"""Rate indication utilities for regulatory compliance filings.

This module supports rate indication summary reporting for regulated markets
such as Arkansas (AR), California (CA), and Germany (GR). It provides a
simple summary table of actual loss ratios, indicated rates, credibility
weights, and selection flags for rate review.

Author: Michael Watson
License: MPL-2.0
"""

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from actuaflow.exceptions import InvalidDataTypeError, InvalidValueError


class RateIndicationSummary:
    """Summarize rate indications for compliance and rate review.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataset containing actual loss, exposure, and indicated rate.
    actual_loss_col : str
        Column containing actual loss amounts.
    exposure_col : str
        Column containing exposure measures (e.g. earned premium, exposure units).
    indicated_rate_col : str
        Column containing the indicated rate or premium for each record.
    credibility_col : str, optional
        Column containing credibility weights. If not provided, all rows are
        treated with equal credibility.
    selection_margin : float, default=0.1
        Relative margin above actual loss ratio that triggers selection for
        further review.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        actual_loss_col: str,
        exposure_col: str,
        indicated_rate_col: str,
        credibility_col: Optional[str] = None,
        selection_margin: float = 0.10,
    ) -> None:
        if not isinstance(data, pd.DataFrame):
            raise InvalidDataTypeError("data must be a pandas DataFrame")

        for col in [actual_loss_col, exposure_col, indicated_rate_col]:
            if col not in data.columns:
                raise InvalidValueError(
                    column=col,
                    constraint=f"Column '{col}' not found in input data",
                )

        self._data = data.copy()
        self.actual_loss_col = actual_loss_col
        self.exposure_col = exposure_col
        self.indicated_rate_col = indicated_rate_col
        self.credibility_col = credibility_col
        self.selection_margin = float(selection_margin)

        if self.selection_margin < 0:
            raise InvalidValueError(
                column="selection_margin",
                constraint="selection_margin must be non-negative",
            )

    def compute(self) -> pd.DataFrame:
        """Compute the rate indication summary table."""
        df = self._data.copy()
        exposure = df[self.exposure_col].replace(0, np.nan)
        df["actual_lr"] = df[self.actual_loss_col] / exposure
        df["actual_lr"] = df["actual_lr"].fillna(0.0)
        df["indicated"] = df[self.indicated_rate_col].astype(float)

        if self.credibility_col and self.credibility_col in df.columns:
            df["credibility"] = df[self.credibility_col].astype(float).fillna(0.0)
        else:
            df["credibility"] = 1.0

        df["selected"] = (
            (df["indicated"] >= df["actual_lr"] * (1.0 + self.selection_margin))
            | (df["actual_lr"] == 0.0)
        )

        return df[["actual_lr", "indicated", "credibility", "selected"]]

    def overall_indication(self) -> float:
        """Return the weighted overall indicated rate."""
        df = self.compute()
        if df.empty:
            return 0.0

        weights = df["credibility"].astype(float)
        if weights.sum() <= 0:
            return float(df["indicated"].mean())

        return float(np.average(df["indicated"], weights=weights))
