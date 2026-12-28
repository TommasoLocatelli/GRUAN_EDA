"""Fit SSM variants and store Parquet summaries, smoothed states, and simulation draws."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

import gruanpy as gp
from gruanpy.ssm.detllt import DeterministicLevelLLT
from gruanpy.ssm.lll import UnivariateLLL
from gruanpy.ssm.llt import UnivariateLLT
from gruanpy.ssm.meas_bias import (
    FixedMeasBiasDetLLT,
    FixedMeasBiasLLL,
    FixedMeasBiasLLT,
)
from gruanpy.ssm.meas_unc import FixedMeasDetLLT, FixedMeasLLL, FixedMeasLLT
from config import OPTIMIZERS, PREPROC_PATHS, RunLayout, SITES, VARIABLES

MODEL_FAMILIES = [
    ("LLL", UnivariateLLL, FixedMeasLLL, FixedMeasBiasLLL),
    ("LLT", UnivariateLLT, FixedMeasLLT, FixedMeasBiasLLT),
    ("DetLLT", DeterministicLevelLLT, FixedMeasDetLLT, FixedMeasBiasDetLLT),
]

N_SIM = 100
SIM_SEED: int | None = 42
MAXITER_MLE = 500
MAXITER_FIXED = 200
SAVE_SIM_DRAWS = True
SIM_DTYPE = np.float32


def _derive_seed(base_seed: int | None, *parts: object) -> int | None:
    if base_seed is None:
        return None
    payload = f"{base_seed}|" + "|".join(str(p) for p in parts)
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=4).hexdigest()
    return int(digest, 16)


def _json_safe_params(results: Any) -> str:
    params = getattr(results, "params", None)
    if params is None:
        return "{}"
    arr = np.asarray(params, dtype=float).ravel()
    names = list(
        getattr(params, "index", None)
        or getattr(results.model, "param_names", None)
        or []
    )
    if len(names) != len(arr):
        names = [f"param_{i}" for i in range(len(arr))]
    payload = {
        str(k): (float(v) if np.isfinite(v) else None)
        for k, v in zip(names, arr)
    }
    return json.dumps(payload)


def _find_component_index(
    results: Any, keyword: str, fallback: int | None = None
) -> int | None:
    smoothed_state = np.asarray(results.smoothed_state, dtype=float)
    if smoothed_state.ndim < 2:
        return None
    names = list(getattr(results.model, "state_names", None) or [])
    for idx, name in enumerate(names):
        if keyword in str(name).lower():
            return idx
    if fallback is not None and 0 <= fallback < smoothed_state.shape[0]:
        return fallback
    return None


def _simulate_states(
    ssm: Any,
    n_sim: int = N_SIM,
    seed: int | None = SIM_SEED,
) -> np.ndarray:
    """Return simulated state draws with shape (n_sim, n_states, n_obs)."""
    if not hasattr(ssm, "simulation_smoother"):
        raise AttributeError(
            f"{type(ssm).__name__} does not expose simulation_smoother()"
        )

    simulator = (
        ssm.simulation_smoother(seed=seed)
        if seed is not None
        else ssm.simulation_smoother()
    )
    simulations: list[np.ndarray] = []
    for _ in range(n_sim):
        simulator.simulate()
        simulations.append(np.asarray(simulator.simulated_state, dtype=SIM_DTYPE))

    draws = np.stack(simulations, axis=0)
    if draws.ndim == 4 and draws.shape[-1] == 1:
        draws = draws[..., 0]
    return draws


def _build_variants(
    obs: np.ndarray,
    uc_2sigma: np.ndarray,
    ucor_2sigma: np.ndarray,
    cor_2sigma: np.ndarray,
    coef: float = 1.0,
) -> tuple[list[tuple[str, str, Any, dict[str, Any], int]], np.ndarray]:
    """Mirror the 3.1 fit variants: mle, fixed_uc, fixed_uc_ucor, fixed_uc_ucor_bias_uc_cor."""
    variants: list[tuple[str, str, Any, dict[str, Any], int]] = []
    uc_equals_ucor = bool(np.allclose(uc_2sigma, ucor_2sigma, equal_nan=True))
    bias_magnitude = 0.5 * cor_2sigma
    has_nonzero_bias = bool(np.any(np.isfinite(bias_magnitude) & (bias_magnitude > 0)))

    meas_unc_total = uc_2sigma * coef
    meas_sigma2_total = (0.5 * meas_unc_total) ** 2

    meas_unc_ucor = ucor_2sigma * coef
    meas_sigma2_ucor = (0.5 * meas_unc_ucor) ** 2

    variants.append(("mle", "base", None, {}, MAXITER_MLE))
    variants.append(("fixed_uc", "fixed", meas_sigma2_total, {}, MAXITER_FIXED))

    if not uc_equals_ucor:
        variants.append(("fixed_uc_ucor", "fixed", meas_sigma2_ucor, {}, MAXITER_FIXED))

    if has_nonzero_bias:
        variants.append((
            "fixed_uc_ucor_bias_uc_cor",
            "bias",
            meas_sigma2_ucor,
            {"bias_magnitude": bias_magnitude},
            MAXITER_FIXED,
        ))

    return variants, bias_magnitude


def _extract_state_rows(
    results: Any,
    obs: np.ndarray,
    bias_magnitude: np.ndarray,
    meta: dict[str, Any],
    time_vals: Any | None,
) -> pd.DataFrame:
    sm_state = np.asarray(results.smoothed_state, dtype=float)
    sm_cov = np.asarray(results.smoothed_state_cov, dtype=float)
    n_obs = len(obs)

    level_mean = sm_state[0]
    level_var = sm_cov[0, 0, :]

    trend_idx = _find_component_index(results, "trend")
    if trend_idx is None:
        trend_idx = _find_component_index(results, "slope")
    trend_mean = sm_state[trend_idx] if trend_idx is not None else np.full(n_obs, np.nan)

    bias_idx = getattr(results.model, "bias_index", None)
    if bias_idx is None:
        bias_idx = _find_component_index(results, "bias")
    if bias_idx is not None and 0 <= int(bias_idx) < sm_state.shape[0]:
        bias_state = sm_state[int(bias_idx)]
        scaled_bias = bias_magnitude * bias_state
        fitted_mean = level_mean + scaled_bias
    else:
        bias_state = np.full(n_obs, np.nan)
        scaled_bias = np.zeros(n_obs, dtype=float)
        fitted_mean = level_mean

    t_col = (
        pd.to_datetime(time_vals, errors="coerce")
        if time_vals is not None
        else pd.Series([pd.NaT] * n_obs)
    )

    return pd.DataFrame({
        "site": meta["site"],
        "pid": meta["pid"],
        "var": meta["var"],
        "model_family": meta["model_family"],
        "variant": meta["variant"],
        "optimizer": meta["optimizer"],
        "step": np.arange(n_obs, dtype=np.int32),
        "time": t_col,
        "obs": obs,
        "level_mean": level_mean,
        "level_var": level_var,
        "trend_mean": trend_mean,
        "bias_state": bias_state,
        "scaled_bias": scaled_bias,
        "fitted_mean": fitted_mean,
    })


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def run_site(
    site: str,
    path: Path,
    fits_root: Path,
    sites_to_skip_existing: bool = True,
    max_profiles: int | None = None,
    pids: set[str] | None = None,
    vars_to_fit: list[str] | None = None,
    optimizers: list[str] | None = None,
    n_sim: int = N_SIM,
    sim_seed: int | None = SIM_SEED,
    save_sim_draws: bool = SAVE_SIM_DRAWS,
) -> None:
    if not path.exists():
        print(f"[{site}] Missing input pickle: {path}")
        return

    site_out = fits_root / site
    summaries_path = site_out / "fit_summaries.parquet"
    states_path = site_out / "smoothed_states.parquet"
    sim_dir = site_out / "sim_states"

    if sites_to_skip_existing and summaries_path.exists() and states_path.exists():
        print(f"[{site}] Already complete, skipping.")
        return

    active_vars = vars_to_fit if vars_to_fit is not None else list(VARIABLES)
    active_opts = optimizers if optimizers is not None else list(OPTIMIZERS)

    dataset = gp.read_pkl(path)
    items = list(dataset.items())
    if pids is not None:
        items = [(pid, gdp) for pid, gdp in items if str(pid) in pids]
    if max_profiles is not None:
        items = items[:max_profiles]

    summary_records: list[dict[str, Any]] = []
    state_frames: list[pd.DataFrame] = []

    for pid, gdp in tqdm(items, desc=f"{site} profiles"):
        data = gdp.data
        time_vals = data["time"] if "time" in data.columns else None

        for var in active_vars:
            if var not in data.columns:
                continue

            obs = pd.to_numeric(data[var], errors="coerce").to_numpy(dtype=float)
            uc_col = f"{var}_uc"
            ucor_col = f"{var}_uc_ucor"
            cor_col = f"{var}_uc_cor"

            uc_2sigma = (
                pd.to_numeric(data[uc_col], errors="coerce").to_numpy(dtype=float)
                if uc_col in data.columns
                else np.full_like(obs, np.nan)
            )
            ucor_2sigma = (
                pd.to_numeric(data[ucor_col], errors="coerce").to_numpy(dtype=float)
                if ucor_col in data.columns
                else uc_2sigma.copy()
            )
            cor_2sigma = (
                pd.to_numeric(data[cor_col], errors="coerce").to_numpy(dtype=float)
                if cor_col in data.columns
                else np.zeros_like(obs)
            )

            variants, bias_magnitude = _build_variants(
                obs, uc_2sigma, ucor_2sigma, cor_2sigma, coef=1.0
            )

            for opt in active_opts:
                for fam_name, base_cls, fixed_cls, bias_cls in MODEL_FAMILIES:
                    for variant, role, sigma2, model_kwargs, maxiter in variants:
                        meta = {
                            "site": site,
                            "pid": str(pid),
                            "var": var,
                            "model_family": fam_name,
                            "variant": variant,
                            "optimizer": opt,
                        }
                        t0 = time.perf_counter()
                        try:
                            if role == "base":
                                ssm = base_cls(obs)
                            elif role == "fixed":
                                ssm = fixed_cls(obs, sigma2)
                            else:
                                ssm = bias_cls(obs, sigma2, **model_kwargs)

                            results = ssm.fit(maxiter=maxiter, method=opt, disp=False)
                            sm_state = np.asarray(results.smoothed_state, dtype=float)
                            level_mean = sm_state[0]

                            bias_idx = getattr(results.model, "bias_index", None)
                            if bias_idx is None:
                                bias_idx = _find_component_index(results, "bias")
                            if bias_idx is not None and 0 <= int(bias_idx) < sm_state.shape[0]:
                                fitted = level_mean + bias_magnitude * sm_state[int(bias_idx)]
                            else:
                                fitted = level_mean

                            resid = obs - fitted
                            valid = np.isfinite(resid)
                            rmse = float(np.sqrt(np.mean(resid[valid] ** 2))) if valid.any() else np.nan
                            mae = float(np.mean(np.abs(resid[valid]))) if valid.any() else np.nan
                            bias = float(np.mean(resid[valid])) if valid.any() else np.nan

                            sim_path = None
                            sim_error = None
                            if save_sim_draws:
                                try:
                                    fit_seed = _derive_seed(
                                        sim_seed, site, pid, var, fam_name, variant, opt
                                    )
                                    sim_draws = _simulate_states(
                                        ssm, n_sim=n_sim, seed=fit_seed
                                    )
                                    sim_file = sim_dir / f"{pid}_{var}_{fam_name}_{variant}_{opt}.npz"
                                    sim_file.parent.mkdir(parents=True, exist_ok=True)
                                    np.savez_compressed(sim_file, simulated_state=sim_draws)
                                    sim_path = str(sim_file)
                                except Exception as sim_exc:
                                    sim_error = str(sim_exc)

                            ret = results.mle_retvals or {}
                            summary_records.append({
                                **meta,
                                "model_class": results.model.__class__.__name__,
                                "status": "ok",
                                "error": None,
                                "sim_error": sim_error,
                                "converged": bool(ret.get("converged", False)),
                                "warnflag": ret.get("warnflag"),
                                "iterations": ret.get("iterations"),
                                "llf": float(results.llf) if np.isfinite(results.llf) else np.nan,
                                "aic": float(results.aic) if np.isfinite(results.aic) else np.nan,
                                "bic": float(results.bic) if np.isfinite(results.bic) else np.nan,
                                "rmse": rmse,
                                "mae": mae,
                                "bias": bias,
                                "params_json": _json_safe_params(results),
                                "sim_path": sim_path,
                                "runtime_s": time.perf_counter() - t0,
                            })
                            state_frames.append(
                                _extract_state_rows(results, obs, bias_magnitude, meta, time_vals)
                            )
                        except Exception as exc:
                            summary_records.append({
                                **meta,
                                "model_class": None,
                                "status": "error",
                                "error": str(exc),
                                "sim_error": None,
                                "converged": False,
                                "warnflag": None,
                                "iterations": None,
                                "llf": np.nan,
                                "aic": np.nan,
                                "bic": np.nan,
                                "rmse": np.nan,
                                "mae": np.nan,
                                "bias": np.nan,
                                "params_json": "{}",
                                "sim_path": None,
                                "runtime_s": time.perf_counter() - t0,
                            })

    if summary_records:
        _write_parquet(pd.DataFrame(summary_records), summaries_path)
    if state_frames:
        _write_parquet(pd.concat(state_frames, ignore_index=True), states_path)

    print(f"[{site}] Saved {len(summary_records)} fit records -> {summaries_path}")
    del dataset, summary_records, state_frames
    gc.collect()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit SSM variants and store Parquet summaries/states + simulation-smoother draws."
    )
    parser.add_argument("--sites", nargs="+", default=list(SITES), choices=list(SITES))
    parser.add_argument("--vars", nargs="+", default=list(VARIABLES))
    parser.add_argument("--optimizers", nargs="+", default=list(OPTIMIZERS))
    parser.add_argument("--max-profiles", type=int, default=10)
    parser.add_argument("--pids", nargs="+", default=None)
    parser.add_argument("--n-sim", type=int, default=N_SIM)
    parser.add_argument("--sim-seed", type=int, default=SIM_SEED)
    parser.add_argument("--no-sim", action="store_true")
    parser.add_argument("--run-id", default=None, help="Run ID under runs/<run_id>/fits.")
    parser.add_argument("--no-skip", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pid_filter = set(args.pids) if args.pids else None
    layout = RunLayout(run_id=args.run_id) if args.run_id else RunLayout()

    for site_key in args.sites:
        run_site(
            site=site_key,
            path=PREPROC_PATHS[site_key],
            fits_root=layout.fits_dir,
            sites_to_skip_existing=not args.no_skip,
            max_profiles=args.max_profiles,
            pids=pid_filter,
            vars_to_fit=args.vars,
            optimizers=args.optimizers,
            n_sim=args.n_sim,
            sim_seed=args.sim_seed,
            save_sim_draws=not args.no_sim,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
python -c "import sys; from pathlib import Path; import importlib.util; repo = Path('.').resolve(); pblh = (repo / 'apps/pblh_unc_v1').resolve(); sys.path[:0] = [str(repo), str(pblh)]; spec = importlib.util.spec_from_file_location('fit_sim', pblh / '3.2_ssm_fit_and_simulate.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); pre_dir = pblh / 'cache/preprocessed_three_test'; layout = mod.RunLayout(run_id='three_test'); [mod.run_site(s, pre_dir / p.name, layout.fits_dir, sites_to_skip_existing=False, max_profiles=3) for s, p in mod.PREPROC_PATHS.items()]"
"""