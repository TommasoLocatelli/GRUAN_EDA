"""
Preprocess GRUAN-style profile datasets (GDPs) after QC flagging:
- Load raw site pickles and exclude PIDs listed in `1.3_flagged_pids.txt`
- For each variable (excluding `time`):
    - keep `<var>` and uncorrelated uncertainty (`<var>_uc_ucor`)
    - combine correlated uncertainty terms (`_scor`, `_tcor`) into `<var>_uc_cor`
    - recompute total uncertainty `<var>_uc`
- Recompute `theta_v` and propagate input uncertainties into:
    `theta_v_uc_ucor`, `theta_v_uc_cor`, and `theta_v_uc`
- Save one preprocessed pickle per site
"""

from pathlib import Path
import pickle
import gruanpy as gp
from gruanpy.physics.formulas import (
    virtual_potential_temperature,
    virtual_potential_temperature_uncertainty,
)
import numpy as np
import pandas as pd

PATHS = {
    "HKO": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_HKO-RS-01.pkl"),
    "LAU": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LAU-RS-02.pkl"),
    "LIN": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LIN-RS-01.pkl"),
}

FLAGGED_PIDS_PATH = Path(r"apps\pblh_unc_v1\1.3_flagged_pids.txt")
OUTPUT_DIR = Path(r"apps\pblh_unc_v1\pkls")

# Base variables (excluding `time`) and their uncertainty columns
VARIABLE_SPECS = {
    "alt": {
        "ucor": "alt_gph_uc_ucor",
        "cor": ["alt_gph_uc_tcor"],
        "uc": "alt_uc",
    },
    "temp": {
        "ucor": "temp_uc_ucor",
        "cor": ["temp_uc_scor", "temp_uc_tcor"],
        "uc": "temp_uc",
    },
    "rh": {
        "ucor": "rh_uc_ucor",
        "cor": ["rh_uc_tcor"],
        "uc": "rh_uc",
    },
    "press": {
        "ucor": "press_gnss_uc_ucor",
        "cor": ["press_gnss_uc_tcor"],
        "uc": "press_uc",
    },
    "wvmr_mass": {
        "ucor": "wvmr_mass_uc_ucor",
        "cor": ["wvmr_mass_uc_scor", "wvmr_mass_uc_tcor"],
        "uc": "wvmr_mass_uc",
    },
    "wmeri": {
        "ucor": "wmeri_uc_ucor",
        "cor": [],
        "uc": "wmeri_uc",
    },
    "wzon": {
        "ucor": "wzon_uc_ucor",
        "cor": [],
        "uc": "wzon_uc",
    },
}


def load_flagged_pids(path: Path = FLAGGED_PIDS_PATH) -> set[str]:
    """Read flagged profile IDs from a text file (one PID per line)."""
    if not path.exists():
        raise FileNotFoundError(f"Flagged PIDs file not found: {path}")
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def load_filtered_sites(
    paths: dict[str, Path] = PATHS,
    excluded_pids: set[str] | None = None,
) -> dict[str, dict]:
    """Load site GDP dictionaries and exclude any PID present in `excluded_pids`."""
    excluded = excluded_pids if excluded_pids is not None else set()
    filtered: dict[str, dict] = {}
    for site, path in paths.items():
        raw_ds = gp.read_pkl(path)
        filtered[site] = {
            pid: gdp for pid, gdp in raw_ds.items() if str(pid) not in excluded
        }
    return filtered


def rss(components: list[np.ndarray]) -> np.ndarray:
    """Root-sum-of-squares across uncertainty arrays while preserving all-NaN rows."""
    valid = [np.asarray(c, dtype=float) for c in components if c is not None]
    if not valid:
        return np.array([], dtype=float)

    stacked = np.stack(valid, axis=0)
    all_nan = np.all(np.isnan(stacked), axis=0)
    out = np.sqrt(np.nansum(stacked**2, axis=0))
    out[all_nan] = np.nan
    return out


def _get_col_or_zeros(df: pd.DataFrame, col: str | None, length: int) -> np.ndarray:
    """Return numeric float array for `col` if present, otherwise zeros."""
    if col and col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    return np.zeros(length, dtype=float)


def _ppm_to_pure_if_needed(arr: np.ndarray, ppm_threshold: float = 1.0) -> np.ndarray:
    """
    Convert ppm -> pure number (kg/kg) only when values appear to be in ppm.
    Values above `ppm_threshold` are treated as ppm; already-pure fractions stay as-is.
    """
    finite_vals = arr[np.isfinite(arr)]
    if finite_vals.size > 0 and np.nanmax(finite_vals) > ppm_threshold:
        return arr * 1e-6
    return arr


def process_variable_uncertainties(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each configured variable (excluding `time`):
    - keep `<var>` and `<var>_uc_ucor`
    - combine correlated uncertainty columns into `<var>_uc_cor`
    - recompute `<var>_uc` from `<var>_uc_ucor` and `<var>_uc_cor`
    """
    n = len(df)
    out = pd.DataFrame(index=df.index)

    if "time" in df.columns:
        out["time"] = df["time"]

    for var, spec in VARIABLE_SPECS.items():
        if var not in df.columns:
            continue

        out[var] = pd.to_numeric(df[var], errors="coerce").to_numpy(dtype=float)

        ucor_arr = _get_col_or_zeros(df, spec.get("ucor"), n)
        out[f"{var}_uc_ucor"] = ucor_arr

        cor_cols = [c for c in spec.get("cor", []) if c in df.columns]
        cor_arr = (
            rss([
                pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
                for c in cor_cols
            ])
            if cor_cols
            else np.zeros(n, dtype=float)
        )
        out[f"{var}_uc_cor"] = cor_arr

        uc_col = spec.get("uc", f"{var}_uc")
        out[uc_col] = rss([ucor_arr, cor_arr])

    return out


def compute_theta_v_with_uncertainties(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute `theta_v` and propagate `temp`, `press`, and `wvmr_mass` uncertainties
    into `theta_v_uc_ucor`, `theta_v_uc_cor`, and `theta_v_uc`.
    """
    required = {"temp", "press", "wvmr_mass"}
    if not required.issubset(df.columns):
        return df

    T = pd.to_numeric(df["temp"], errors="coerce").to_numpy(dtype=float)
    p = pd.to_numeric(df["press"], errors="coerce").to_numpy(dtype=float)
    r = _ppm_to_pure_if_needed(
        pd.to_numeric(df["wvmr_mass"], errors="coerce").to_numpy(dtype=float)
    )

    T_ucor = _get_col_or_zeros(df, "temp_uc_ucor", len(df))
    p_ucor = _get_col_or_zeros(df, "press_uc_ucor", len(df))
    r_ucor = _ppm_to_pure_if_needed(
        _get_col_or_zeros(df, "wvmr_mass_uc_ucor", len(df))
    )

    T_cor = _get_col_or_zeros(df, "temp_uc_cor", len(df))
    p_cor = _get_col_or_zeros(df, "press_uc_cor", len(df))
    r_cor = _ppm_to_pure_if_needed(
        _get_col_or_zeros(df, "wvmr_mass_uc_cor", len(df))
    )

    df = df.copy()
    df["theta_v"] = virtual_potential_temperature(T, p, r)
    df["theta_v_uc_ucor"] = virtual_potential_temperature_uncertainty(
        T, p, r, T_ucor, p_ucor, r_ucor
    )
    df["theta_v_uc_cor"] = virtual_potential_temperature_uncertainty(
        T, p, r, T_cor, p_cor, r_cor
    )
    df["theta_v_uc"] = rss([
        df["theta_v_uc_ucor"].to_numpy(),
        df["theta_v_uc_cor"].to_numpy(),
    ])

    return df


def preprocess_site(dataset: dict) -> dict:
    """Apply uncertainty consolidation and `theta_v` propagation across a site."""
    for _, gdp in dataset.items():
        clean_df = process_variable_uncertainties(gdp.data)
        gdp.data = compute_theta_v_with_uncertainties(clean_df)
    return dataset


def save_preprocessed_pickles(
    sites: dict[str, dict],
    output_dir: Path = OUTPUT_DIR,
    suffix: str = "_preprocessed.pkl",
) -> dict[str, Path]:
    """Save one preprocessed pickle per site and return {site: path}."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    for site, dataset in sites.items():
        out_path = output_dir / f"gdp_2024_{site}{suffix}"
        with open(out_path, "wb") as f:
            pickle.dump(dataset, f)
        saved[site] = out_path
    return saved


if __name__ == "__main__":
    flagged_pids = load_flagged_pids(FLAGGED_PIDS_PATH)
    sites = load_filtered_sites(PATHS, excluded_pids=flagged_pids)

    for site, dataset in sites.items():
        preprocess_site(dataset)

    saved_paths = save_preprocessed_pickles(sites, output_dir=OUTPUT_DIR)
    print(f"Excluded {len(flagged_pids)} flagged PIDs.")
    for site, out_path in saved_paths.items():
        print(f"  {site}: {len(sites[site])} profiles -> {out_path}")