"""Preprocess GRUAN-style profile datasets (GDPs) after QC flagging.

- Load raw site pickles from cache/raw_pickles/ and exclude flagged PIDs
- Convert `wvmr_mass` and its uncertainty components from ppm to pure number (1e-6)
- Combine correlated uncertainty terms (`_scor`, `_tcor`) into `<var>_uc_cor` via RSS
- Recompute total uncertainty `<var>_uc` via RSS and interpolate uncertainty gaps
- Compute `theta_v` using `gruanpy.physics.constants.Poisson_exponent` and propagate
  `temp`, `press`, and `wvmr_mass` uncertainties
- Save one preprocessed pickle per site into cache/preprocessed/
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import gruanpy as gp
from gruanpy.physics.constants import Poisson_exponent, p0 as DEFAULT_P0_HPA
from config import FLAGGED_PIDS_PATH, PREPROC_PKL_DIR, RAW_PKL_PATHS, SITES

# Unit conversion & thermodynamic constants
PPM_TO_PURE = 1e-6
VIRT_TEMP_COEFF = 0.61

# Base variables (excluding `time`) and their uncertainty columns
VARIABLE_SPECS: dict[str, dict[str, object]] = {
    "alt": {
        "ucor": "alt_gph_uc_ucor",
        "cor": ["alt_gph_uc_tcor"],
        "uc": "alt_uc",
        "scale": 1.0,
    },
    "temp": {
        "ucor": "temp_uc_ucor",
        "cor": ["temp_uc_scor", "temp_uc_tcor"],
        "uc": "temp_uc",
        "scale": 1.0,
    },
    "rh": {
        "ucor": "rh_uc_ucor",
        "cor": ["rh_uc_tcor"],
        "uc": "rh_uc",
        "scale": 1.0,
    },
    "press": {
        "ucor": "press_gnss_uc_ucor",
        "cor": ["press_gnss_uc_tcor"],
        "uc": "press_uc",
        "scale": 1.0,
    },
    "wvmr_mass": {
        "ucor": "wvmr_mass_uc_ucor",
        "cor": ["wvmr_mass_uc_scor", "wvmr_mass_uc_tcor"],
        "uc": "wvmr_mass_uc",
        "scale": PPM_TO_PURE,
    },
    "wmeri": {
        "ucor": "wmeri_uc_ucor",
        "cor": [],
        "uc": "wmeri_uc",
        "scale": 1.0,
    },
    "wzon": {
        "ucor": "wzon_uc_ucor",
        "cor": [],
        "uc": "wzon_uc",
        "scale": 1.0,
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
    paths: dict[str, Path] = RAW_PKL_PATHS,
    excluded_pids: set[str] | None = None,
) -> dict[str, dict]:
    """Load site GDP dictionaries and exclude any PID present in `excluded_pids`."""
    excluded = excluded_pids if excluded_pids is not None else set()
    filtered: dict[str, dict] = {}
    for site, path in paths.items():
        if not path.exists():
            continue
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


def interpolate_series(arr: np.ndarray, method: str = "linear") -> np.ndarray:
    """Interpolate missing values (`NaN`) in a 1D array across interior and edge gaps."""
    s = pd.Series(np.asarray(arr, dtype=float))
    if not s.isna().any():
        return s.to_numpy(dtype=float)
    if not s.notna().any():
        return np.zeros(len(s), dtype=float)
    return s.interpolate(method=method, limit_direction="both").to_numpy(dtype=float)


def interpolate_uncertainty_columns(df: pd.DataFrame, method: str = "linear") -> pd.DataFrame:
    """Interpolate `NaN` gaps in all uncertainty columns while leaving variable gaps intact."""
    out = df.copy()
    uc_cols = [col for col in out.columns if "_uc" in col]
    for col in uc_cols:
        out[col] = interpolate_series(out[col].to_numpy(dtype=float), method=method)
    return out


def _get_numeric_col(
    df: pd.DataFrame,
    col: str | None,
    length: int,
    scale: float = 1.0,
    default_zeros: bool = True,
) -> np.ndarray:
    """Return scaled numeric float array for `col`, or zeros/NaNs if missing."""
    if col and col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float) * scale
    if default_zeros:
        return np.zeros(length, dtype=float)
    return np.full(length, np.nan, dtype=float)


def process_variable_uncertainties(df: pd.DataFrame) -> pd.DataFrame:
    """Consolidate correlated/total uncertainties and interpolate uncertainty gaps."""
    n = len(df)
    out = pd.DataFrame(index=df.index)

    if "time" in df.columns:
        out["time"] = df["time"]

    for var, spec in VARIABLE_SPECS.items():
        if var not in df.columns:
            continue

        scale = float(spec.get("scale", 1.0))
        out[var] = _get_numeric_col(df, var, n, scale=scale, default_zeros=False)

        ucor_col = spec.get("ucor")
        ucor_arr = _get_numeric_col(
            df, str(ucor_col) if ucor_col else None, n, scale=scale, default_zeros=True
        )
        out[f"{var}_uc_ucor"] = interpolate_series(ucor_arr)

        cor_spec = list(spec.get("cor", []))  # type: ignore[arg-type]
        cor_cols = [c for c in cor_spec if c in df.columns]
        cor_arr = (
            rss([
                _get_numeric_col(df, c, n, scale=scale, default_zeros=True)
                for c in cor_cols
            ])
            if cor_cols
            else np.zeros(n, dtype=float)
        )
        out[f"{var}_uc_cor"] = interpolate_series(cor_arr)

        uc_col = str(spec.get("uc", f"{var}_uc"))
        out[uc_col] = interpolate_series(
            rss([out[f"{var}_uc_ucor"].to_numpy(), out[f"{var}_uc_cor"].to_numpy()])
        )

    return out


def compute_theta_v_with_uncertainties(
    df: pd.DataFrame,
    p0: float = DEFAULT_P0_HPA,
    kappa: float = Poisson_exponent,
    virt_coeff: float = VIRT_TEMP_COEFF,
) -> pd.DataFrame:
    """Compute `theta_v` and propagate `temp`, `press`, and `wvmr_mass` uncertainties."""
    required = {"temp", "press", "wvmr_mass"}
    if not required.issubset(df.columns):
        return df

    n = len(df)
    T = _get_numeric_col(df, "temp", n, scale=1.0, default_zeros=False)
    p = _get_numeric_col(df, "press", n, scale=1.0, default_zeros=False)
    r = _get_numeric_col(df, "wvmr_mass", n, scale=1.0, default_zeros=False)

    T_ucor = interpolate_series(_get_numeric_col(df, "temp_uc_ucor", n, default_zeros=True))
    p_ucor = interpolate_series(_get_numeric_col(df, "press_uc_ucor", n, default_zeros=True))
    r_ucor = interpolate_series(_get_numeric_col(df, "wvmr_mass_uc_ucor", n, default_zeros=True))

    T_cor = interpolate_series(_get_numeric_col(df, "temp_uc_cor", n, default_zeros=True))
    p_cor = interpolate_series(_get_numeric_col(df, "press_uc_cor", n, default_zeros=True))
    r_cor = interpolate_series(_get_numeric_col(df, "wvmr_mass_uc_cor", n, default_zeros=True))

    exner_factor = (p0 / p) ** kappa
    moist_factor = 1.0 + virt_coeff * r

    theta_v = T * exner_factor * moist_factor
    dtheta_dT = exner_factor * moist_factor
    dtheta_dp = -kappa * T * exner_factor * (moist_factor / p)
    dtheta_dr = virt_coeff * T * exner_factor

    theta_v_ucor = interpolate_series(rss([dtheta_dT * T_ucor, dtheta_dp * p_ucor, dtheta_dr * r_ucor]))
    theta_v_cor = interpolate_series(rss([dtheta_dT * T_cor, dtheta_dp * p_cor, dtheta_dr * r_cor]))
    theta_v_uc = interpolate_series(rss([theta_v_ucor, theta_v_cor]))

    out = df.copy()
    out["theta_v"] = theta_v
    out["theta_v_uc_ucor"] = theta_v_ucor
    out["theta_v_uc_cor"] = theta_v_cor
    out["theta_v_uc"] = theta_v_uc
    return interpolate_uncertainty_columns(out)


def preprocess_site(dataset: dict) -> dict:
    """Apply uncertainty consolidation, gap interpolation, and `theta_v` propagation."""
    for _, gdp in dataset.items():
        clean_df = process_variable_uncertainties(gdp.data)
        gdp.data = compute_theta_v_with_uncertainties(clean_df)
    return dataset


def save_preprocessed_pickles(
    sites: dict[str, dict],
    output_dir: Path = PREPROC_PKL_DIR,
    suffix: str = "_preprocessed.pkl",
) -> dict[str, Path]:
    """Save one preprocessed pickle per site and return {site: path}."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    for site, dataset in sites.items():
        out_path = output_dir / f"gdp_2024_{site}{suffix}"
        with open(out_path, "wb") as f:
            pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
        saved[site] = out_path
    return saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess raw GRUAN GDP pickles.")
    parser.add_argument("--sites", nargs="+", default=SITES, choices=SITES)
    parser.add_argument("--flagged-pids", type=Path, default=FLAGGED_PIDS_PATH)
    parser.add_argument("--output-dir", type=Path, default=PREPROC_PKL_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    flagged_pids = load_flagged_pids(args.flagged_pids)
    selected_paths = {site: RAW_PKL_PATHS[site] for site in args.sites}
    sites = load_filtered_sites(selected_paths, excluded_pids=flagged_pids)

    for dataset in sites.values():
        preprocess_site(dataset)

    saved_paths = save_preprocessed_pickles(sites, output_dir=args.output_dir)
    print(f"Excluded {len(flagged_pids)} flagged PIDs.")
    for site, out_path in saved_paths.items():
        print(f"  {site}: {len(sites[site])} profiles -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

    three_test="""
    python -c "import sys; from pathlib import Path; import importlib.util; pblh = Path('apps/pblh_unc_v1').resolve(); sys.path.insert(0, str(pblh)); spec = importlib.util.spec_from_file_location('preproc', pblh / '2.1_preprocessing.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); raw_dir = pblh / 'cache/raw_pickles_three_test'; out_dir = pblh / 'cache/preprocessed_three_test'; flagged_path = pblh / 'runs/three_test/assessments/1.3_flagged_pids.txt'; flagged = mod.load_flagged_pids(flagged_path) if flagged_path.exists() else set(); paths = {s: raw_dir / p.name for s, p in mod.RAW_PKL_PATHS.items()}; sites = mod.load_filtered_sites(paths, excluded_pids=flagged); [mod.preprocess_site(ds) for ds in sites.values()]; saved = mod.save_preprocessed_pickles(sites, output_dir=out_dir); print(saved)"
    """

    full_run="""
    $env:PYTHONPATH = "apps\pblh_unc_v1"
    python apps\pblh_unc_v1\2.1_preprocessing.py
    """