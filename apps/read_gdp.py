"""Example code to read GDP data."""

from __future__ import annotations

from pathlib import Path
import gruanpy as gp

file_paths = [
    Path("data/gdp_examples/BAR-RS-01_2_RS41-GDP_001_20180227T193000_1-000-001.nc"),
    Path("data/gdp_examples/BAR-RS-01_2_RS92-GDP_002_20090101T060000_1-000-001.nc"),
    Path("data/gdp_examples/LIN-RS-01_2_IMS-100-GDP_002_20220107T093400_1-002-001.nc"),
    Path("data/gdp_examples/LIN-RS-01_2_RS-11G-GDP_001_20141008T000000_1-004-001.nc"),
]

gdp = gp.read_gdp(file_paths[1], upper_bound=True)
print(gdp.summary())
print(gdp.global_attrs)
print(gdp.data)
print(gdp.variables_attrs)