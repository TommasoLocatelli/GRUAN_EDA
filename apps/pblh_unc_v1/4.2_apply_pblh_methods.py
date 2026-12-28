"""Compute PBLH estimates across observations, smoothed states, and simulation draws."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

import gruanpy as gp
from gruanpy.physics.pblh import apply_pblh_methods
from config import (
    MODEL_FAMILIES,
    OPTIMIZERS,
    PBLH_METHODS,
    PREPROC_PATHS,
    RunLayout,
    SITES,
    VARIANTS,
    VARIABLES,
)


def _extract_pblh_values(df_in: pd.DataFrame) -> dict[str, float]:
    """Apply PBLH methods on a copy and return {method_name: height_m}."""
    work = df_in.copy()
    vals = apply_pblh_methods(work, methods=list(PBLH_METHODS), values=True)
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
    fits_root: Path,
    pblh_root: Path,
    skip_existing: bool = True,
    include_sims: bool = True,
    save_pickle_backup: bool = False,
) -> Path | None:
    pkl_path = PREPROC_PATHS.get(site)
    if pkl_path is None or not pkl_path.exists():
        print(f"[{site}] Missing preprocessed pickle: {pkl_path}")
        return None

    site_fit = fits_root / site
    states_path = site_fit / "smoothed_states.parquet"
    sim_dir = site_fit / "sim_states"

    if not states_path.exists():
        print(f"[{site}] Missing smoothed_states.parquet: {states_path}")
        return None

    site_out = pblh_root / site
    out_parquet = site_out / "pblh_results.parquet"
    if skip_existing and out_parquet.exists():
        print(f"[{site}] Already exists, skipping: {out_parquet}")
        return out_parquet

    dataset = gp.read_pkl(pkl_path)
    states_df = pd.read_parquet(states_path)
    states_df["pid"] = states_df["pid"].astype(str)

    sub_all = states_df[
        states_df["optimizer"].isin(OPTIMIZERS)
        & states_df["model_family"].isin(MODEL_FAMILIES)
        & states_df["variant"].isin(VARIANTS)
    ].copy()

    if sub_all.empty:
        print(f"[{site}] No matching rows in smoothed_states.parquet")
        return None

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

            # 3. Simulation draws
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

    if save_pickle_backup:
        out_df.to_pickle(site_out / "pblh_results.pkl")

    print(f"[{site}] Saved {len(out_df)} rows -> {out_parquet}")
    del dataset, states_df, sub_all, records, out_df
    gc.collect()
    return out_parquet


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute PBLH estimates for 3.2 SSM outputs.")
    parser.add_argument("--sites", nargs="+", default=list(SITES), choices=list(SITES))
    parser.add_argument("--run-id", default=None, help="Run ID under runs/<run_id>/.")
    parser.add_argument("--no-sims", action="store_true", help="Skip Monte Carlo simulation draws.")
    parser.add_argument("--no-skip", action="store_true", help="Overwrite existing Parquet files.")
    parser.add_argument("--pickle-backup", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    layout = RunLayout(run_id=args.run_id) if args.run_id else RunLayout()
    for site in args.sites:
        run_site(
            site=site,
            fits_root=layout.fits_dir,
            pblh_root=layout.pblh_dir,
            skip_existing=not args.no_skip,
            include_sims=not args.no_sims,
            save_pickle_backup=args.pickle_backup,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
python -c "import sys; from pathlib import Path; import importlib.util; repo = Path('.').resolve(); pblh = (repo / 'apps/pblh_unc_v1').resolve(); sys.path[:0] = [str(repo), str(pblh)]; spec = importlib.util.spec_from_file_location('apply_pblh', pblh / '4.2_apply_pblh_methods.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); pre_dir = pblh / 'cache/preprocessed_three_test'; mod.PREPROC_PATHS.update({s: pre_dir / p.name for s, p in mod.PREPROC_PATHS.items()}); layout = mod.RunLayout(run_id='three_test'); [mod.run_site(s, layout.fits_dir, layout.pblh_dir, skip_existing=False, include_sims=True) for s in mod.SITES]"
"""