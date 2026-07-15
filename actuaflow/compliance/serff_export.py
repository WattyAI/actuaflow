"""SERFF export utilities for rate filing and compliance.

This module exports rating relativities to SERFF-compliant XML and flat CSV
formats for regulatory filings.

Author: Michael Watson
License: MPL-2.0
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from actuaflow.exceptions import InvalidDataTypeError, InvalidValueError


class SERFFExporter:
    """Export rating relativities in SERFF-compatible formats."""

    def __init__(
        self,
        rating_relativities: Optional[pd.DataFrame] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        self.rating_relativities = rating_relativities
        self.metadata = metadata or {}

    def _validate_relativities(self) -> None:
        if self.rating_relativities is None:
            raise InvalidDataTypeError("rating_relativities must be provided")
        required_columns = {"variable", "level", "relativity"}
        missing = required_columns - set(self.rating_relativities.columns)
        if missing:
            raise InvalidValueError(
                column=", ".join(missing),
                constraint="rating_relativities must contain variable, level, and relativity columns",
            )

    def export_xml(self, output_path: str) -> None:
        """Export the rating relativities to a SERFF-compliant XML file."""
        self._validate_relativities()
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        root = ET.Element("SERFFExport")
        header = ET.SubElement(root, "Header")
        for key, value in self.metadata.items():
            item = ET.SubElement(header, key)
            item.text = str(value)

        variables = ET.SubElement(root, "Variables")
        for _, row in self.rating_relativities.iterrows():
            variable = ET.SubElement(variables, "Variable")
            ET.SubElement(variable, "Name").text = str(row["variable"])
            ET.SubElement(variable, "Level").text = str(row["level"])
            ET.SubElement(variable, "Relativity").text = str(row["relativity"])

        tree = ET.ElementTree(root)
        tree.write(str(output_file), encoding="UTF-8", xml_declaration=True)

    def export_csv(self, output_path: str) -> None:
        """Export the rating relativities to a flat CSV file."""
        self._validate_relativities()
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        self.rating_relativities.to_csv(
            str(output_file),
            index=False,
            columns=["variable", "level", "relativity"],
        )
