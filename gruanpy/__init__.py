# Public API for the gruanpy package
# --- GDP ---
from .gdp.download import search_gdp, download_gdp, exec_cds_request
from .gdp.read import read_cdm, read_gdp, read_netcdf, read_pkl
from .gdp.time_utils import *
# --- Physics ---
from .physics.formulas import *
from .physics.constants import *
from .physics.pblh import *
# --- Plots ---
from .plots import color_map
# --- SSM ---
from .ssm.lll import UnivariateLLL
from .ssm.llt import UnivariateLLT
from .ssm.detllt import DeterministicLevelLLT
from .ssm.meas_unc import FixedMeasLLL, FixedMeasLLT, FixedMeasDetLLT
from .ssm.meas_bias import (
    BiasLLL, BiasLLT, BiasDetLLT,
    FixedMeasBiasLLL, FixedMeasBiasLLT, FixedMeasBiasDetLLT,
)

# Public API
__all__ = [
    # GDP
    "search_gdp",
    "download_gdp",
    "exec_cds_request",
    "read_cdm",
    "read_gdp",
    "read_netcdf",
    "read_pkl",

    # SSM
    "UnivariateLLL",
    "UnivariateLLT",
    "DeterministicLevelLLT",
    "FixedMeasLLL",
    "FixedMeasLLT",
    "FixedMeasDetLLT",
    "BiasLLL",
    "BiasLLT",
    "BiasDetLLT",
    "FixedMeasBiasLLL",
    "FixedMeasBiasLLT",
    "FixedMeasBiasDetLLT",
]

# Add physics exports explicitly (functions + constants + classes)
__all__ += [
    name for name, obj in globals().items()
    if getattr(obj, "__module__", "").startswith("gruanpy.physics")
]

__all__ += [
    name for name, obj in globals().items()
    if getattr(obj, "__module__", "").startswith("gruanpy.gdp.time_utils")
]