from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import gruanpy as gp
from gruanpy.physics.pblh import apply_pblh_methods
import numpy as np
import pandas as pd
from tqdm import tqdm

FIT_ROOT = Path(r"apps\pblh_unc_v1\outputs\3.2_ten_test")
OUT_ROOT = Path(r"apps\pblh_unc_v1\outputs\4.2_pblh_methods")

PREPROC_PATHS: dict[str, Path] = {
    "HKO": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_HKO_preprocessed.pkl"),
    "LAU": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LAU_preprocessed.pkl"),
    "LIN": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LIN_preprocessed.pkl"),
}

SITES = ["HKO", "LAU", "LIN"]
OPTIMIZERS = ["powell", "lbfgs", "nm"]  # e.g. ["powell", "lbfgs", "nm"]
MODEL_FAMILIES = ["LLL", "LLT", "DetLLT"]  # e.g. ["LLL", "LLT", "DetLLT"]
VARIANTS = [
    "mle",
    "fixed_uc",
    "fixed_uc_ucor",
    "fixed_uc_ucor_bias_uc_cor",
]

VARIABLES = ["alt", "theta_v", "rh", "wzon", "wmeri"]
PBLH_METHODS = ["pblh_pm", "pblh_theta", "pblh_rh", "pblh_Ri"]

SKIP_EXISTING = True
INCLUDE_SIMS = True
SAVE_PICKLE_BACKUP = False


def _extract_pblh_values(df_in: pd.DataFrame) -> dict[str, float]:
    """Apply PBLH methods on a copy and return {method_name: height_m}."""
    work = df_in.copy()
    vals = apply_pblh_methods(work, methods=PBLH_METHODS, values=True)
    out: dict[str, float] = {}
    for method, val in zip(PBLH_METHODS, vals):
        out[method] = float(val) if val is not None and np.isfinite(val) else np.nan
    return out


def _load_sim_draws(
    sim_dir: Path, pid: str, var: str, fam: str, variant: str, opt: str
) -> np.ndarray | None:
    """Load simulated level draws with shape (n_sim, n_obs) if present."""
    path = sim_dir / f"{pid}_{var}_{fam}_{variant}_{opt}.npz"
    if not path.exists():
        return None
    with np.load(path) as z:
        draws = np.asarray(z["simulated_state"], dtype=float)
    if draws.ndim == 3:
        return draws[:, 0, :]
    if draws.ndim == 2:
        return draws
    return None


def _build_profile_df(base_df: pd.DataFrame, var_series: dict[str, np.ndarray]) -> pd.DataFrame:
    """Return a copy of base_df with available variable arrays aligned by length."""
    out = base_df.copy()
    for var, vals in var_series.items():
        if len(vals) == len(out):
            out[var] = vals
    return out


def run_site(
    site: str,
    fit_root: Path = FIT_ROOT,
    out_root: Path = OUT_ROOT,
    skip_existing: bool = SKIP_EXISTING,
    include_sims: bool = INCLUDE_SIMS,
) -> Path | None:
    pkl_path = PREPROC_PATHS.get(site)
    if pkl_path is None or not pkl_path.exists():
        print(f"[{site}] Missing preprocessed pickle: {pkl_path}")
        return None

    site_fit = fit_root / site
    summaries_path = site_fit / "fit_summaries.parquet"
    states_path = site_fit / "smoothed_states.parquet"
    sim_dir = site_fit / "sim_states"

    if not states_path.exists():
        print(f"[{site}] Missing smoothed_states.parquet: {states_path}")
        return None

    site_out = out_root / site
    out_parquet = site_out / "pblh_results.parquet"
    if skip_existing and out_parquet.exists():
        print(f"[{site}] Already exists, skipping: {out_parquet}")
        return out_parquet

    dataset = gp.read_pkl(pkl_path)
    states_df = pd.read_parquet(states_path)
    states_df["pid"] = states_df["pid"].astype(str)

    # Filter to configured combos that actually exist in smoothed_states.parquet
    sub_all = states_df[
        states_df["optimizer"].isin(OPTIMIZERS)
        & states_df["model_family"].isin(MODEL_FAMILIES)
        & states_df["variant"].isin(VARIANTS)
    ].copy()

    if sub_all.empty:
        print(f"[{site}] No matching rows in smoothed_states.parquet")
        return None

    # Optional lookup of sim_path from fit_summaries if present
    sim_path_lookup: dict[tuple[str, str, str, str, str], str] = {}
    if summaries_path.exists() and "sim_path" in pd.read_parquet(summaries_path, columns=["sim_path"]).columns:
        sum_df = pd.read_parquet(summaries_path)
        sum_df["pid"] = sum_df["pid"].astype(str)
        for row in sum_df.itertuples(index=False):
            sp = getattr(row, "sim_path", None)
            if sp:
                key = (
                    str(getattr(row, "pid")),
                    str(getattr(row, "var")),
                    str(getattr(row, "model_family")),
                    str(getattr(row, "variant")),
                    str(getattr(row, "optimizer")),
                )
                sim_path_lookup[key] = str(sp)

    records: list[dict[str, Any]] = []
    pids = [str(p) for p in dict.fromkeys(sub_all["pid"]) if str(p) in dataset]

    for pid in tqdm(pids, desc=f"{site} PBLH"):
        base_data = dataset[pid].data
        n_obs = len(base_data)

        # 1. Observations (once per PID)
        try:
            obs_vals = _extract_pblh_values(base_data)
            records.append({
                "site": site,
                "pid": pid,
                "optimizer": None,
                "model_family": None,
                "variant": None,
                "source": "obs",
                "sim_idx": -1,
                "status": "ok",
                "error": None,
                **obs_vals,
            })
        except Exception as exc:
            records.append({
                "site": site,
                "pid": pid,
                "optimizer": None,
                "model_family": None,
                "variant": None,
                "source": "obs",
                "sim_idx": -1,
                "status": "error",
                "error": str(exc),
                **{m: np.nan for m in PBLH_METHODS},
            })

        sub_pid = sub_all[sub_all["pid"] == pid]
        combos = (
            sub_pid[["optimizer", "model_family", "variant"]]
            .drop_duplicates()
            .itertuples(index=False)
        )

        for opt, fam, variant in combos:
            sub_combo = sub_pid[
                (sub_pid["optimizer"] == opt)
                & (sub_pid["model_family"] == fam)
                & (sub_pid["variant"] == variant)
            ]

            # 2. Smoothed states
            smooth_series: dict[str, np.ndarray] = {}
            for var in VARIABLES:
                v_df = sub_combo[sub_combo["var"] == var].sort_values("step")
                if not v_df.empty and len(v_df) == n_obs:
                    col = "fitted_mean" if "fitted_mean" in v_df.columns else "level_mean"
                    smooth_series[var] = pd.to_numeric(v_df[col], errors="coerce").to_numpy(dtype=float)

            smooth_df = _build_profile_df(base_data, smooth_series)
            try:
                sm_vals = _extract_pblh_values(smooth_df)
                records.append({
                    "site": site,
                    "pid": pid,
                    "optimizer": opt,
                    "model_family": fam,
                    "variant": variant,
                    "source": "smoothed",
                    "sim_idx": -1,
                    "status": "ok",
                    "error": None,
                    **sm_vals,
                })
            except Exception as exc:
                records.append({
                    "site": site,
                    "pid": pid,
                    "optimizer": opt,
                    "model_family": fam,
                    "variant": variant,
                    "source": "smoothed",
                    "sim_idx": -1,
                    "status": "error",
                    "error": str(exc),
                    **{m: np.nan for m in PBLH_METHODS},
                })

            if not include_sims:
                continue

            # 3. Each simulation draw (no MC aggregation)
            sim_by_var: dict[str, np.ndarray] = {}
            for var in VARIABLES:
                draws = _load_sim_draws(sim_dir, pid, var, fam, variant, opt)
                if draws is not None and draws.shape[1] == n_obs:
                    sim_by_var[var] = draws

            n_sim = min((arr.shape[0] for arr in sim_by_var.values()), default=0)
            for i in range(n_sim):
                draw_df = _build_profile_df(
                    base_data, {var: arr[i] for var, arr in sim_by_var.items()}
                )
                try:
                    sim_vals = _extract_pblh_values(draw_df)
                    records.append({
                        "site": site,
                        "pid": pid,
                        "optimizer": opt,
                        "model_family": fam,
                        "variant": variant,
                        "source": "sim",
                        "sim_idx": int(i),
                        "status": "ok",
                        "error": None,
                        **sim_vals,
                    })
                except Exception as exc:
                    records.append({
                        "site": site,
                        "pid": pid,
                        "optimizer": opt,
                        "model_family": fam,
                        "variant": variant,
                        "source": "sim",
                        "sim_idx": int(i),
                        "status": "error",
                        "error": str(exc),
                        **{m: np.nan for m in PBLH_METHODS},
                    })

    site_out.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(records)
    out_df.to_parquet(out_parquet, index=False)

    if SAVE_PICKLE_BACKUP:
        out_df.to_pickle(site_out / "pblh_results.pkl")

    print(f"[{site}] Saved {len(out_df)} rows -> {out_parquet}")
    del dataset, states_df, sub_all, records, out_df
    gc.collect()
    return out_parquet


def run_all(sites: list[str] = SITES) -> None:
    for site in sites:
        run_site(site=site)


if __name__ == "__main__":
    run_all()