"""I/O utilities for reading GRUAN Data Products (GDP), CDM files, NetCDF, and pickles."""

from __future__ import annotations

import os
import pickle
import warnings
from typing import Any, Sequence

import pandas as pd
import xarray as xr

from gruanpy.gdp.data_models import GDP, NETCDF
from gruanpy.physics.pblh import apply_upper_bound


def _extract_attrs(dataset: xr.Dataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract global and variable attributes from an open xarray Dataset."""
    global_attrs = pd.DataFrame(dataset.attrs.items(), columns=["Attribute", "Value"])
    variables_attrs = pd.DataFrame(
        [{**var.attrs, "variable": var_name} for var_name, var in dataset.data_vars.items()]
    )
    return global_attrs, variables_attrs


def read_gdp(
    file_path: str | os.PathLike[str],
    only_global_attrs: bool = False,
    upper_bound: bool | int | float = False,
    columns: Sequence[str] | bool = False,
) -> GDP:
    """Read a GRUAN GDP NetCDF file and return a GDP object."""
    with xr.open_dataset(file_path) as content:
        global_attrs = pd.DataFrame(content.attrs.items(), columns=["Attribute", "Value"])

        if only_global_attrs:
            return GDP(global_attrs, None, None)

        data = content.to_dataframe()
        if "alt" in data.columns:
            data = data.sort_values(by="alt")
        elif "alt" in data.index.names:
            data = data.sort_index(level="alt")
        data = data.reset_index()

        if isinstance(upper_bound, bool):
            if upper_bound:
                data = apply_upper_bound(data)
        elif isinstance(upper_bound, (int, float)):
            data = apply_upper_bound(data, upper_bound=upper_bound)

        if columns:
            valid_cols = [c for c in columns if c in data.columns]
            missing_cols = set(columns) - set(valid_cols)
            if missing_cols:
                warnings.warn(
                    f"Missing requested columns in {file_path}: {sorted(missing_cols)}",
                    UserWarning,
                    stacklevel=2,
                )
            data = data[valid_cols]

        _, variables_attrs = _extract_attrs(content)

    return GDP(global_attrs, data, variables_attrs)


def read_cdm(file_path: str | os.PathLike[str]) -> GDP:
    """Read a CDM-format GDP file (.nc, .netcdf, or .csv)."""
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()

    if ext in {".nc", ".netcdf"}:
        return read_gdp(file_path, upper_bound=False)
    if ext == ".csv":
        data = pd.read_csv(file_path)
        return GDP(None, data, None)

    raise ValueError(f"Unsupported file extension: {ext}")


def read_netcdf(file_path: str | os.PathLike[str]) -> NETCDF:
    """Read a generic NetCDF file into a NETCDF object."""
    with xr.open_dataset(file_path) as content:
        global_attrs, variables_attrs = _extract_attrs(content)
        data = content.to_dataframe().reset_index()

    return NETCDF(global_attrs, data, variables_attrs)


def read_pkl(path: str | os.PathLike[str]) -> Any:
    """Load and return a Python object from a pickle file."""
    with open(path, "rb") as f:
        return pickle.load(f)