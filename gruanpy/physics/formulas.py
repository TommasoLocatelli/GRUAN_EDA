"""Atmospheric thermodynamic and boundary-layer formulas with uncertainty propagation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gruanpy.physics.constants import (
    EPSILON,
    G0,
    Poisson_exponent,
    R_DRY_AIR,
    R_WATER_VAPOR,
    p0,
)

KELVIN_OFFSET = 273.15


def from_celsius_to_kelvin(T_c):
    """Convert temperature from Celsius to Kelvin."""
    return T_c + KELVIN_OFFSET


def from_kelvin_to_celsius(T_k):
    """Convert temperature from Kelvin to Celsius."""
    return T_k - KELVIN_OFFSET


def virtual_temperature(T, e, p):
    """Calculate the virtual temperature (K) from T (K), e (hPa), and p (hPa)."""
    return T / (1.0 - (e / p) * (1.0 - EPSILON))


def virtual_temperature_uncertainty(T, e, p, T_uc, e_uc, p_uc):
    """Calculate the uncertainty in virtual temperature (K)."""
    denom = p - e * (1.0 - EPSILON)
    dTv_dT = 1.0 / (1.0 - (e / p) * (1.0 - EPSILON))
    dTv_dp = T * e * (1.0 - EPSILON) / (denom**2)
    dTv_de = p * T * (1.0 - EPSILON) / (denom**2)
    return np.sqrt((dTv_dT * T_uc) ** 2 + (dTv_de * e_uc) ** 2 + (dTv_dp * p_uc) ** 2)


def potential_temperature(T, p, p0=p0):
    """Calculate the potential temperature (K) via the Poisson equation."""
    return T * (p0 / p) ** Poisson_exponent


def potential_temperature_uncertainty(T, p, T_uc, p_uc, p0=p0):
    """Calculate the uncertainty in potential temperature (K)."""
    ratio = (p0 / p) ** Poisson_exponent
    dtheta_dT = ratio
    dtheta_dp = -(Poisson_exponent * T * ratio) / p
    return np.sqrt((dtheta_dT * T_uc) ** 2 + (dtheta_dp * p_uc) ** 2)


def virtual_potential_temperature(T, p, r, p0=p0):
    """Calculate the virtual potential temperature (K) from mixing ratio r (kg/kg)."""
    return T * (p0 / p) ** Poisson_exponent * (1.0 + 0.61 * r)


def virtual_potential_temperature_uncertainty(T, p, r, T_uc, p_uc, r_uc, p0=p0):
    """Calculate the uncertainty in virtual potential temperature (K)."""
    ratio = (p0 / p) ** Poisson_exponent
    moisture = 1.0 + 0.61 * r
    dthv_dT = ratio * moisture
    dthv_dp = -(Poisson_exponent * T * ratio * moisture) / p
    dthv_dr = 0.61 * T * ratio
    return np.sqrt((dthv_dT * T_uc) ** 2 + (dthv_dp * p_uc) ** 2 + (dthv_dr * r_uc) ** 2)


def virtual_potential_temperature_inverse(thv, p, r, p0=p0):
    """Calculate temperature (K) from virtual potential temperature (K)."""
    return thv / ((p0 / p) ** Poisson_exponent * (1.0 + 0.61 * r))


def virtual_potential_temperature_inverse_uncertainty(thv, p, r, thv_uc, p_uc, r_uc, p0=p0):
    """Calculate uncertainty in temperature (K) inverted from virtual potential temperature."""
    factor_p = (p / p0) ** Poisson_exponent
    factor_r = 1.0 / (1.0 + 0.61 * r)

    dT_dthv = factor_p * factor_r
    dT_dp = thv * factor_r * Poisson_exponent * (p / p0) ** (Poisson_exponent - 1.0) / p0
    dT_dr = -0.61 * thv * factor_p * (factor_r**2)

    return np.sqrt((dT_dthv * thv_uc) ** 2 + (dT_dp * p_uc) ** 2 + (dT_dr * r_uc) ** 2)


def tetens_equation(T):
    """Calculate saturation vapor pressure (hPa) from T (K) using Tetens' formula."""
    T_c = T - KELVIN_OFFSET
    return 6.1078 * np.exp((17.27 * T_c) / (T_c + 237.3))


def saturation_vapor_pressure_uncertainty(T, T_uc):
    """Calculate uncertainty in saturation vapor pressure (hPa) from Tetens' formula."""
    T_c = T - KELVIN_OFFSET
    denom = T_c + 237.3
    es = 6.1078 * np.exp((17.27 * T_c) / denom)
    des_dT = es * (17.27 * 237.3) / (denom**2)
    return np.abs(des_dT) * T_uc


def water_vapor_saturation_mass(es, p):
    """Calculate saturation mixing ratio (kg/kg) from es (hPa) and p (hPa)."""
    return EPSILON * es / (p - es)


def mixing_ratio_from_RH(RH, ws):
    """Calculate mixing ratio (kg/kg) from relative humidity (%) and saturation mixing ratio."""
    return (RH / 100.0) * ws


def water_vapor_pressure_from_RH(RH, es):
    """Calculate vapor pressure (hPa) from relative humidity (%) and es (hPa)."""
    return (RH / 100.0) * es


def water_vapor_pressure_uncertainty(RH, es, RH_uc, es_uc):
    """Calculate uncertainty in vapor pressure (hPa) from RH (%) and es (hPa) uncertainties."""
    return np.sqrt((es * RH_uc / 100.0) ** 2 + (RH * es_uc / 100.0) ** 2)


def density_of_dry_air(pd, T):
    """Calculate dry air density (kg/m^3) from partial pressure pd (hPa) and T (K)."""
    p_pa = pd * 100.0
    return p_pa / (R_DRY_AIR * T)


def density_of_water_vapor(e, T):
    """Calculate water vapor density (kg/m^3) from vapor pressure e (hPa) and T (K)."""
    e_pa = e * 100.0
    return e_pa / (R_WATER_VAPOR * T)


def specific_humidity_from_mixing_ratio(w):
    """Calculate specific humidity (kg/kg) from mixing ratio w (kg/kg)."""
    return w / (1.0 + w)


def finite_difference_gradient(variable, altitude):
    """Calculate the vertical gradient d(variable)/d(altitude) via forward/backward differences."""
    if isinstance(variable, pd.Series) and isinstance(altitude, pd.Series):
        return variable.diff() / altitude.diff()

    var_arr = np.asarray(variable, dtype=float)
    alt_arr = np.asarray(altitude, dtype=float)
    grad = np.full(var_arr.shape, np.nan, dtype=float)
    if var_arr.size >= 2:
        grad[1:] = np.diff(var_arr) / np.diff(alt_arr)
    return grad


def finite_difference_gradient_uncertainty(variable, altitude, variable_uc, altitude_uc):
    """Calculate uncertainty in the finite-difference vertical gradient."""
    if (
        isinstance(variable, pd.Series)
        and isinstance(altitude, pd.Series)
        and isinstance(variable_uc, pd.Series)
        and isinstance(altitude_uc, pd.Series)
    ):
        dvar = variable.diff()
        dalt = altitude.diff()
        dvar_uc = variable_uc**2 + variable_uc.shift(1) ** 2
        dalt_uc = altitude_uc**2 + altitude_uc.shift(1) ** 2
        return np.sqrt((dvar_uc / dalt) ** 2 + (dvar * dalt_uc / (dalt**2)) ** 2)

    var_arr = np.asarray(variable, dtype=float)
    alt_arr = np.asarray(altitude, dtype=float)
    var_uc_arr = np.asarray(variable_uc, dtype=float)
    alt_uc_arr = np.asarray(altitude_uc, dtype=float)

    grad_uc = np.full(var_arr.shape, np.nan, dtype=float)
    if var_arr.size >= 2:
        dvar = np.diff(var_arr)
        dalt = np.diff(alt_arr)
        dvar_uc = var_uc_arr[1:] ** 2 + var_uc_arr[:-1] ** 2
        dalt_uc = alt_uc_arr[1:] ** 2 + alt_uc_arr[:-1] ** 2
        grad_uc[1:] = np.sqrt((dvar_uc / dalt) ** 2 + (dvar * dalt_uc / (dalt**2)) ** 2)
    return grad_uc


def bulk_richardson_number(virtual_pot_temp_s, virtual_pot_temp, z, u, v, g=G0):
    """Calculate the bulk Richardson number without mid-point interpolation."""
    numerator = (g / virtual_pot_temp_s) * (virtual_pot_temp - virtual_pot_temp_s) * z
    denominator = u**2 + v**2
    return numerator / denominator


def bulk_richardson_number_uncertainty_np(
    thv_s,
    thv,
    z,
    u,
    v,
    thv_s_unc,
    thv_unc,
    z_unc,
    u_unc,
    v_unc,
    g=G0,
):
    """Calculate uncertainty in the bulk Richardson number using NumPy arrays."""
    thv_s = np.asarray(thv_s, dtype=float)
    thv = np.asarray(thv, dtype=float)
    z = np.asarray(z, dtype=float)
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    thv_s_unc = np.asarray(thv_s_unc, dtype=float)
    thv_unc = np.asarray(thv_unc, dtype=float)
    z_unc = np.asarray(z_unc, dtype=float)
    u_unc = np.asarray(u_unc, dtype=float)
    v_unc = np.asarray(v_unc, dtype=float)

    C = u**2 + v**2
    B = (thv - thv_s) * z

    dRi_dthv = (g / thv_s) * (z / C)
    dRi_dthvs = -(g / thv_s**2) * (B / C) - (g / thv_s) * (z / C)
    dRi_dz = (g / thv_s) * ((thv - thv_s) / C)
    dRi_du = -(2.0 * u / C**2) * (g / thv_s) * B
    dRi_dv = -(2.0 * v / C**2) * (g / thv_s) * B

    return np.sqrt(
        (dRi_dthv * thv_unc) ** 2
        + (dRi_dthvs * thv_s_unc) ** 2
        + (dRi_dz * z_unc) ** 2
        + (dRi_du * u_unc) ** 2
        + (dRi_dv * v_unc) ** 2
    )