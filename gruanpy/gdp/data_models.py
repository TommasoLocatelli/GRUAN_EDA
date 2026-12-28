"""Data models for NetCDF and GRUAN Data Product (GDP) containers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class NETCDF:
    """General data model for NetCDF datasets."""

    global_attrs: pd.DataFrame | None = None
    data: pd.DataFrame | None = None
    variables_attrs: pd.DataFrame | None = None

    def get_global_attr(self, attribute: str, default: Any = None) -> Any:
        """Return a global attribute value if present, otherwise ``default``."""
        if self.global_attrs is None or self.global_attrs.empty:
            return default
        matches = self.global_attrs.loc[
            self.global_attrs["Attribute"] == attribute, "Value"
        ]
        if matches.empty:
            return default
        return matches.iloc[0]

    def summary(self) -> dict[str, Any]:
        """Return a concise structural summary of the dataset."""
        return {
            "type": type(self).__name__,
            "rows": 0 if self.data is None else len(self.data),
            "columns": [] if self.data is None else list(self.data.columns),
            "global_attrs_count": 0 if self.global_attrs is None else len(self.global_attrs),
            "variables_count": (
                0 if self.variables_attrs is None else len(self.variables_attrs)
            ),
        }


class GDP(NETCDF):
    """General data model for GRUAN Data Products (GDP)."""