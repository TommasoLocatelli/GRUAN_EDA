"""Methods to estimate the Planetary Boundary Layer Height (PBLH) from radiosonde profiles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gruanpy.physics.formulas import (
    bulk_richardson_number,
    finite_difference_gradient,
    finite_difference_gradient_uncertainty,
    mixing_ratio_from_RH,
    potential_temperature,
    potential_temperature_uncertainty,
    saturation_vapor_pressure_uncertainty,
    specific_humidity_from_mixing_ratio,
    tetens_equation,
    virtual_potential_temperature,
    virtual_temperature,
    virtual_temperature_uncertainty,
    water_vapor_pressure_from_RH,
    water_vapor_pressure_uncertainty,
    water_vapor_saturation_mass,
)

COLUMNS_OF_INTEREST = [
    "time",
    "alt",
    "alt_uc",
    "alt_gph_uc_ucor",
    "alt_gph_uc_tcor",
    "temp",
    "temp_uc",
    "temp_uc_ucor",
    "temp_uc_scor",
    "temp_uc_tcor",
    "theta_v",
    "theta_v_uc_ucor",
    "theta_v_uc_cor",
    "rh",
    "rh_uc",
    "rh_uc_ucor",
    "rh_uc_tcor",
    "press",
    "press_uc",
    "press_gnss_uc_ucor",
    "press_gnss_uc_tcor",
    "wvmr_mass",
    "wvmr_mass_uc",
    "wvmr_mass_uc_ucor",
    "wvmr_mass_uc_scor",
    "wvmr_mass_uc_tcor",
    "wmeri",
    "wmeri_uc",
    "wmeri_uc_ucor",
    "wzon",
    "wzon_uc",
    "wzon_uc_ucor",
]


def _ensure_column(df: pd.DataFrame, col: str, values) -> None:
    if col not in df.columns:
        df[col] = values


def _ensure_moisture_and_virtual_theta(
    data: pd.DataFrame,
    propagate_uncertainty: bool = False,
    *,
    theta_col: str = "virtual_theta",
) -> str:
    """Populate saturation vapor pressure, vapor pressure, Tv, and virtual theta if absent."""
    _ensure_column(data, "es", tetens_equation(data["temp"]))
    if propagate_uncertainty and "es_uc" not in data.columns:
        data["es_uc"] = saturation_vapor_pressure_uncertainty(data["temp"], data["temp_uc"])

    _ensure_column(data, "e", water_vapor_pressure_from_RH(data["rh"], data["es"]))
    if propagate_uncertainty and "e_uc" not in data.columns:
        data["e_uc"] = water_vapor_pressure_uncertainty(
            data["rh"], data["es"], data["rh_uc"], data["es_uc"]
        )

    _ensure_column(
        data,
        "virtual_temp",
        virtual_temperature(data["temp"], data["e"], data["press"]),
    )
    if propagate_uncertainty and "virtual_temp_uc" not in data.columns:
        data["virtual_temp_uc"] = virtual_temperature_uncertainty(
            data["temp"],
            data["e"],
            data["press"],
            data["temp_uc"],
            data["e_uc"],
            data["press_uc"],
        )

    _ensure_column(
        data,
        theta_col,
        potential_temperature(data["virtual_temp"], data["press"]),
    )
    theta_uc_col = f"{theta_col}_uc"
    if propagate_uncertainty and theta_uc_col not in data.columns:
        data[theta_uc_col] = potential_temperature_uncertainty(
            data["virtual_temp"],
            data["press"],
            data["virtual_temp_uc"],
            data["press_uc"],
        )
    return theta_col


def apply_upper_bound(
    data: pd.DataFrame,
    upper_bound: float = 3500,
    apply: bool = True,
) -> pd.DataFrame | float:
    """Filter profile up to ``alt.min() + upper_bound`` or return that threshold."""
    ground_level = data["alt"].min()
    bound = ground_level + upper_bound
    if apply:
        return data[data["alt"] <= bound].copy()
    return bound


def parcel_method(
    data: pd.DataFrame,
    propagate_uncertainty: bool = False,
    inplace: bool = False,
) -> pd.DataFrame:
    """Estimate PBLH using the parcel method (Seidel et al., 2010)."""
    out = data if inplace else data.copy()
    _ensure_moisture_and_virtual_theta(
        out, propagate_uncertainty=propagate_uncertainty, theta_col="virtual_theta"
    )

    out["pblh_pm"] = 0
    surface_virtual_potential_temperature = out["virtual_theta"].iloc[0]
    crossing_idx = out.index[out["virtual_theta"] > surface_virtual_potential_temperature]
    if len(crossing_idx) > 0:
        out.at[crossing_idx[0], "pblh_pm"] = 1
    else:
        out.at[out.index[0], "pblh_pm"] = 1
    return out


def potential_temperature_gradient(
    data: pd.DataFrame,
    virtual: bool = False,
    propagate_uncertainty: bool = False,
    inplace: bool = False,
) -> pd.DataFrame:
    """Estimate PBLH from the maximum vertical gradient of (virtual) potential temperature."""
    out = data if inplace else data.copy()
    if virtual:
        temp_col = _ensure_moisture_and_virtual_theta(
            out, propagate_uncertainty=propagate_uncertainty, theta_col="virtual_theta"
        )
    else:
        temp_col = "theta"
        _ensure_column(out, temp_col, potential_temperature(out["temp"], out["press"]))
        if propagate_uncertainty and "theta_uc" not in out.columns:
            out["theta_uc"] = potential_temperature_uncertainty(
                out["temp"], out["press"], out["temp_uc"], out["press_uc"]
            )

    out["theta_gradient"] = finite_difference_gradient(out[temp_col], out["alt"])
    if propagate_uncertainty and "theta_gradient_uc" not in out.columns:
        out["theta_gradient_uc"] = finite_difference_gradient_uncertainty(
            out[temp_col], out["alt"], out[f"{temp_col}_uc"], out["alt_uc"]
        )

    out["pblh_theta"] = 0
    candidates = out.loc[out.index > 1, "theta_gradient"].dropna()
    if not candidates.empty:
        out.at[candidates.idxmax(), "pblh_theta"] = 1
    return out


def RH_gradient(
    data: pd.DataFrame,
    propagate_uncertainty: bool = False,
    inplace: bool = False,
) -> pd.DataFrame:
    """Estimate PBLH from the minimum vertical gradient of relative humidity."""
    out = data if inplace else data.copy()
    out["rh_gradient"] = finite_difference_gradient(out["rh"], out["alt"])
    if propagate_uncertainty and "rh_gradient_uc" not in out.columns:
        out["rh_gradient_uc"] = finite_difference_gradient_uncertainty(
            out["rh"], out["alt"], out["rh_uc"], out["alt_uc"]
        )

    out["pblh_rh"] = 0
    candidates = out["rh_gradient"].dropna()
    if not candidates.empty:
        out.at[candidates.idxmin(), "pblh_rh"] = 1
    return out


def specific_humidity_gradient(
    data: pd.DataFrame,
    propagate_uncertainty: bool = False,
    inplace: bool = False,
) -> pd.DataFrame:
    """Estimate PBLH from the minimum vertical gradient of specific humidity."""
    out = data if inplace else data.copy()
    _ensure_column(out, "es", tetens_equation(out["temp"]))
    if propagate_uncertainty and "es_uc" not in out.columns:
        out["es_uc"] = saturation_vapor_pressure_uncertainty(out["temp"], out["temp_uc"])

    _ensure_column(out, "ws", water_vapor_saturation_mass(out["es"], out["press"]))
    _ensure_column(out, "w", mixing_ratio_from_RH(out["rh"], out["ws"]))
    _ensure_column(out, "q", specific_humidity_from_mixing_ratio(out["w"]))

    out["q_gradient"] = finite_difference_gradient(out["q"], out["alt"])
    out["pblh_q"] = 0
    candidates = out.loc[out.index > 1, "q_gradient"].dropna()
    if not candidates.empty:
        out.at[candidates.idxmin(), "pblh_q"] = 1
    return out


def bulk_richardson_number_method(
    data: pd.DataFrame,
    propagate_uncertainty: bool = False,
    wvmr_scale: float = 1e-6,
    ri_critical: float = 0.25,
    inplace: bool = False,
) -> pd.DataFrame:
    """Estimate PBLH using the bulk Richardson number criterion."""
    out = data if inplace else data.copy()
    _ensure_column(out, "es", tetens_equation(out["temp"]))
    if propagate_uncertainty and "es_uc" not in out.columns:
        out["es_uc"] = saturation_vapor_pressure_uncertainty(out["temp"], out["temp_uc"])

    _ensure_column(out, "e", water_vapor_pressure_from_RH(out["rh"], out["es"]))

    out["virtual_theta"] = virtual_potential_temperature(
        out["temp"], out["press"], out["wvmr_mass"] * wvmr_scale
    )
    out["uspeed"] = out["wzon"]
    out["vspeed"] = out["wmeri"]

    thv_surf = out["virtual_theta"].iloc[0]
    out["Ri_b"] = bulk_richardson_number(
        thv_surf,
        out["virtual_theta"],
        out["alt"],
        out["uspeed"],
        out["vspeed"],
    )

    out["pblh_Ri"] = 0
    idx = out.index[out["Ri_b"] > ri_critical]
    if len(idx) > 0:
        out.at[idx[0], "pblh_Ri"] = 1
    return out


def apply_pblh_methods(
    data: pd.DataFrame,
    methods: list[str] | None = None,
    values: bool = False,
    propagate_uncertainty: bool = False,
    inplace: bool = False,
) -> pd.DataFrame | tuple[float | None, ...]:
    """Apply selected PBLH estimation methods and optionally return heights."""
    if methods is None:
        methods = ["pblh_pm", "pblh_theta", "pblh_rh", "pblh_Ri"]

    out = data if inplace else data.copy()
    if "pblh_pm" in methods:
        out = parcel_method(out, propagate_uncertainty=propagate_uncertainty, inplace=True)
    if "pblh_theta" in methods:
        out = potential_temperature_gradient(
            out, virtual=True, propagate_uncertainty=propagate_uncertainty, inplace=True
        )
    if "pblh_rh" in methods:
        out = RH_gradient(out, propagate_uncertainty=propagate_uncertainty, inplace=True)
    if "pblh_q" in methods:
        out = specific_humidity_gradient(
            out, propagate_uncertainty=propagate_uncertainty, inplace=True
        )
    if "pblh_Ri" in methods:
        out = bulk_richardson_number_method(
            out, propagate_uncertainty=propagate_uncertainty, inplace=True
        )

    if values:
        heights = []
        for method in methods:
            if method in out.columns and (out[method] == 1).any():
                heights.append(out.loc[out[method] == 1, "alt"].iloc[0])
            else:
                heights.append(None)
        return tuple(heights)
    return out