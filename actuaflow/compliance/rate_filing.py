"""Rate filing package support for regulatory compliance filings.

This module provides a filing package container for rate indications,
anti-discrimination checks, dislocation analysis, and report generation
for regulated marketplaces such as AR, CA, and GR.

Author: Michael Watson
License: MPL-2.0
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from actuaflow.compliance.rate_indication import RateIndicationSummary
from actuaflow.exceptions import InvalidDataTypeError, InvalidValueError

logger = logging.getLogger(__name__)


class RateFilingPackage:
    """Encapsulate a rate filing package for regulatory submission."""

    def __init__(
        self,
        filing_name: str,
        jurisdiction: str,
        data: Optional[pd.DataFrame] = None,
    ) -> None:
        self.filing_name = filing_name
        self.jurisdiction = jurisdiction
        self.data = data.copy() if data is not None else None
        self.indications: List[RateIndicationSummary] = []
        self.dislocation_analyses: List[Any] = []

    def add_rate_indication(self, indication: RateIndicationSummary) -> None:
        """Add a rate indication summary to the filing package."""
        if not isinstance(indication, RateIndicationSummary):
            raise InvalidDataTypeError(
                "indication must be a RateIndicationSummary instance"
            )
        self.indications.append(indication)

    def add_dislocation_analysis(self, optimizer: Any) -> None:
        """Attach a dislocation analysis object to the filing package."""
        self.dislocation_analyses.append(optimizer)

    def anti_discrimination_check(
        self,
        protected_cols: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Perform anti-discrimination checks on protected groups.

        The check flags any protected attribute where the ratio between the
        maximum and minimum group mean premium exceeds 1.5.
        """
        if self.data is None:
            raise InvalidDataTypeError("Rate filing package has no data to inspect")

        df = self.data.copy()
        premium_col = None
        for candidate in ["predicted_premium", "indicated", "indicated_rate", "premium"]:
            if candidate in df.columns:
                premium_col = candidate
                break

        if premium_col is None:
            raise InvalidValueError(
                column="data",
                constraint=(
                    "Input data must contain one of [predicted_premium, indicated, "
                    "indicated_rate, premium]"
                ),
            )

        protected_cols = list(protected_cols) if protected_cols is not None else []
        if not protected_cols:
            protected_cols = [
                col
                for col in df.select_dtypes(include=["object", "category"]).columns
                if col != premium_col
            ]

        results: List[Dict[str, Any]] = []
        for col in protected_cols:
            if col not in df.columns:
                continue
            group_means = df.groupby(col)[premium_col].mean().dropna()
            if len(group_means) < 2:
                continue

            minimum = group_means.min()
            maximum = group_means.max()
            ratio = float(np.inf if minimum == 0 else maximum / minimum)
            flag = ratio > 1.5
            results.append(
                {
                    "protected_column": col,
                    "min_group": group_means.idxmin(),
                    "max_group": group_means.idxmax(),
                    "min_mean_premium": float(minimum),
                    "max_mean_premium": float(maximum),
                    "max_min_ratio": ratio,
                    "flagged": bool(flag),
                }
            )

        return pd.DataFrame(results)

    def generate_pdf_report(self, output_path: str) -> None:
        """Generate a PDF filing report summarizing rate indications and checks."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        html = self._generate_html_report()

        try:
            from weasyprint import HTML

            HTML(string=html).write_pdf(str(output_file))
            return
        except ImportError:
            logger.debug("WeasyPrint not available for PDF generation")

        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.pdfgen import canvas

            c = canvas.Canvas(str(output_file), pagesize=letter)
            text_lines = html.split("\n")
            x, y = 36, 750
            for line in text_lines:
                c.drawString(x, y, line)
                y -= 14
                if y < 36:
                    c.showPage()
                    y = 750
            c.save()
            return
        except ImportError:
            logger.debug("ReportLab not available for PDF generation")

        raise ImportError(
            "Unable to generate PDF report: install WeasyPrint or ReportLab"
        )

    def _generate_html_report(self) -> str:
        model_card = self.generate_model_card()
        indications = len(self.indications)
        dislocations = len(self.dislocation_analyses)

        html_lines = [
            "<html><head><meta charset='UTF-8'><title>Rate Filing Report</title></head><body>",
            f"<h1>{self.filing_name} Filing Report</h1>",
            f"<p>Jurisdiction: {self.jurisdiction}</p>",
            f"<p>Indications: {indications}</p>",
            f"<p>Dislocation analyses: {dislocations}</p>",
            "<pre>",
            model_card,
            "</pre>",
            "</body></html>",
        ]

        return "\n".join(html_lines)

    def generate_model_card(self) -> str:
        """Generate a markdown model card summarizing the filing package."""
        lines = [
            f"# Rate Filing Model Card: {self.filing_name}",
            f"- Jurisdiction: {self.jurisdiction}",
            f"- Number of rate indications: {len(self.indications)}",
            f"- Number of dislocation analyses: {len(self.dislocation_analyses)}",
        ]

        if self.indications:
            overall = [ind.overall_indication() for ind in self.indications]
            lines.append(f"- Overall indicated rate summary: {np.nanmean(overall):.6f}")

        if self.data is not None:
            lines.append(f"- Data rows available for checks: {len(self.data)}")
            premium_cols = [
                c for c in ["predicted_premium", "indicated", "premium"] if c in self.data.columns
            ]
            if premium_cols:
                lines.append(f"- Premium column used for checks: {premium_cols[0]}")

        if self.dislocation_analyses:
            analysis_names = [type(opt).__name__ for opt in self.dislocation_analyses]
            lines.append(f"- Dislocation analysis objects: {', '.join(analysis_names)}")

        return "\n".join(lines)
