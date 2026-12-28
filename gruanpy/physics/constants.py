"""Physical and thermodynamic constants for atmospheric boundary-layer calculations."""

from __future__ import annotations

from dataclasses import dataclass

# Temperature conversion offset (K - °C)
KELVIN_OFFSET: float = 273.15

# Gas constants and molecular weights
R_STAR: float = 8.3145  # J/(mol·K) Universal gas constant
R_DRY_AIR: float = 287.05  # J/(kg·K) Specific gas constant for dry air
R_WATER_VAPOR: float = 461.495  # J/(kg·K) Specific gas constant for water vapor
M_DRY_AIR: float = 0.0289647  # kg/mol Molar mass of dry air
M_WATER_VAPOR: float = 0.01801528  # kg/mol Molar mass of water vapor
EPSILON: float = 0.622  # Dimensionless ratio of molar masses (M_WATER_VAPOR / M_DRY_AIR)

# Thermodynamic & lapse-rate parameters
C_P_DRY_AIR: float = 1005.7  # J/(kg·K) Specific heat capacity of dry air at constant pressure
Poisson_exponent: float = R_DRY_AIR / C_P_DRY_AIR  # Dimensionless Poisson exponent for dry air
DRY_ADIABATIC_LAPSE_RATE: float = 9.8  # K/km Dry adiabatic lapse rate
G0: float = 9.80665  # m/s² Standard gravitational acceleration
RIC: float = 0.25  # Dimensionless critical Richardson number for turbulence
p0: float = 1000.0  # hPa Reference pressure for potential temperature calculations


@dataclass(frozen=True)
class PhysicalConstants:
    """Immutable container for atmospheric constants when explicit injection is desired."""

    kelvin_offset: float = KELVIN_OFFSET
    r_star: float = R_STAR
    r_dry_air: float = R_DRY_AIR
    r_water_vapor: float = R_WATER_VAPOR
    m_dry_air: float = M_DRY_AIR
    m_water_vapor: float = M_WATER_VAPOR
    epsilon: float = EPSILON
    c_p_dry_air: float = C_P_DRY_AIR
    dry_adiabatic_lapse_rate: float = DRY_ADIABATIC_LAPSE_RATE
    g0: float = G0
    ric: float = RIC
    p0: float = p0

    @property
    def poisson_exponent(self) -> float:
        """Dimensionless Poisson exponent for dry air."""
        return self.r_dry_air / self.c_p_dry_air