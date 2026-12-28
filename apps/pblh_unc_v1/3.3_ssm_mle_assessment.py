"""Diagnostic and model-selection assessment for 3.2 SSM fit summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import gruanpy as gp
from config import PREPROC_PATHS, RunLayout, SITES, VARIABLES

PALETTE: dict[str, str] = {"LLL": "#1f77b4", "LLT": "#ff7f0e", "DetLLT": "#2ca02c"}


def _parse_params(raw: object) -> dict:
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def load_summaries(
    fits_root: Path,
    sites: list[str] = SITES,
) -> pd.DataFrame:
    frames = []
    for site in sites:
        p = fits_root / site / "fit_summaries.parquet"
        if not p.exists():
            print(f"[warn] Missing {p}, skipping.")
            continue
        df = pd.read_parquet(p)
        if "site" not in df.columns:
            df["site"] = site
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No fit_summaries.parquet files found under {fits_root}")

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"var": "variable", "model_family": "model", "llf": "loglik"})
    df["pid"] = df["pid"].astype(str)
    df["converged"] = df["converged"].fillna(False).astype(bool)

    for col in ["loglik", "aic", "bic", "rmse", "mae", "bias", "runtime_s"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "params_json" in df.columns:
        params_df = pd.json_normalize(df["params_json"].map(_parse_params))
        for col in params_df.columns:
            if col not in df.columns:
                df[col] = pd.to_numeric(params_df[col], errors="coerce")

    return df


# ---------------------------------------------------------------------------
# Step 1: Dataset Integrity & Fit Health
# ---------------------------------------------------------------------------
def step1_integrity(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 80 + "\nSTEP 1: INTEGRITY CHECK\n" + "=" * 80)
    if "status" in df.columns:
        print("Status counts:\n", df["status"].value_counts(dropna=False))

    errors = df[df.get("error").notna()] if "error" in df.columns else pd.DataFrame()
    if not errors.empty:
        print(f"\nErrors ({len(errors)} rows) - top messages:")
        print(errors["error"].value_counts().head(10))

    metric_cols = [c for c in ["loglik", "aic", "bic", "rmse", "mae", "bias"] if c in df.columns]
    ok = df[df["status"] == "ok"] if "status" in df.columns else df
    print("\nNon-finite counts in OK fits:", ok[metric_cols].isna().sum().to_dict())

    if "sim_path" in df.columns:
        sim_paths = [Path(p) for p in ok["sim_path"].dropna().unique()]
        missing_sims = 0
        invalid_sims = 0
        sample_shape = None
        for p in sim_paths:
            if not p.exists():
                missing_sims += 1
                continue
            try:
                with np.load(p) as z:
                    arr = z["simulated_state"]
                if arr.ndim < 2 or not np.isfinite(arr).any():
                    invalid_sims += 1
                elif sample_shape is None:
                    sample_shape = arr.shape
            except Exception:
                invalid_sims += 1
        print(
            f"Sim files checked: {len(sim_paths)} | missing: {missing_sims} | "
            f"invalid: {invalid_sims} | sample shape: {sample_shape}"
        )

    return ok


# ---------------------------------------------------------------------------
# Step 2: Optimizer Selection
# ---------------------------------------------------------------------------
def step2_optimizer(ok: pd.DataFrame, selected_optimizer: str | None = None) -> str:
    print("\n" + "=" * 80 + "\nSTEP 2: OPTIMIZER SELECTION\n" + "=" * 80)
    conv_tbl = (
        ok.groupby("optimizer")
        .agg(
            n=("converged", "size"),
            n_conv=("converged", "sum"),
            conv_rate=("converged", "mean"),
            med_runtime_s=("runtime_s", "median"),
        )
        .sort_values("conv_rate", ascending=False)
        .round(3)
    )
    print(conv_tbl)

    conv = ok[ok["converged"] & ok["loglik"].notna()].copy()
    if not conv.empty:
        keys = ["site", "pid", "variable", "model", "variant"]
        best_idx = conv.groupby(keys)["loglik"].idxmax()
        best_opt = conv.loc[best_idx, "optimizer"].value_counts(normalize=True).mul(100).round(1)
        print("\nShare of highest loglik (%):\n", best_opt)

    if selected_optimizer is not None:
        return selected_optimizer
    return str(conv_tbl.index[0])


# ---------------------------------------------------------------------------
# Step 3: Model Family Selection (LLL vs LLT vs DetLLT)
# ---------------------------------------------------------------------------
def step3_model_family(ok: pd.DataFrame, optimizer: str) -> None:
    print(f"\n" + "=" * 80 + f"\nSTEP 3: MODEL FAMILY SELECTION (opt={optimizer})\n" + "=" * 80)
    sub = ok[(ok["optimizer"] == optimizer) & ok["converged"]].copy()
    if sub.empty:
        print("No converged rows for selected optimizer.")
        return

    for criterion in ["aic", "bic"]:
        valid = sub[sub[criterion].notna()]
        if valid.empty:
            continue
        winners = valid.loc[valid.groupby(["site", "pid", "variable", "variant"])[criterion].idxmin()]
        counts = winners.groupby(["variable", "variant", "model"]).size().unstack(fill_value=0)
        print(f"\n{criterion.upper()} winners:")
        print(counts)


# ---------------------------------------------------------------------------
# Step 4: Uncertainty & Bias Variant Comparison
# ---------------------------------------------------------------------------
def step4_uncertainty(ok: pd.DataFrame, optimizer: str, show_plots: bool = True) -> None:
    print(f"\n" + "=" * 80 + f"\nSTEP 4: UNCERTAINTY & BIAS VARIANTS (opt={optimizer})\n" + "=" * 80)
    sub = ok[(ok["optimizer"] == optimizer) & ok["converged"]].copy()
    if sub.empty:
        print("No converged rows for selected optimizer.")
        return

    sub["variable"] = pd.Categorical(sub["variable"], list(VARIABLES), ordered=True)
    tbl = (
        sub.groupby(["variable", "model", "variant"], observed=False)[["rmse", "mae", "bias"]]
        .mean()
        .round(6)
    )
    print(tbl)

    if not show_plots:
        return

    for var in VARIABLES:
        piv = sub[sub["variable"] == var].pivot_table(
            index=["model", "site", "pid"], columns="variant", values="rmse"
        )
        if not {"mle", "fixed_uc"}.issubset(piv.columns):
            continue
        piv = piv.dropna(subset=["mle", "fixed_uc"])
        if piv.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.scatterplot(
            data=piv, x="mle", y="fixed_uc", hue="model", palette=PALETTE, alpha=0.5, ax=ax
        )
        lo = float(min(piv["mle"].min(), piv["fixed_uc"].min()))
        hi = float(max(piv["mle"].max(), piv["fixed_uc"].max()))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_title(f"{var} RMSE: MLE vs fixed_uc")
        fig.tight_layout()
        plt.show()
        plt.close(fig)


# ---------------------------------------------------------------------------
# Step 5: Variance / Sigma Diagnostics
# ---------------------------------------------------------------------------
def step5_sigma(ok: pd.DataFrame, optimizer: str, sites: list[str] = SITES) -> None:
    print(f"\n" + "=" * 80 + f"\nSTEP 5: SIGMA DIAGNOSTICS (opt={optimizer})\n" + "=" * 80)
    sub = ok[(ok["optimizer"] == optimizer) & ok["converged"]].copy()
    if sub.empty:
        print("No converged rows for selected optimizer.")
        return

    for src, dst in [
        ("sigma2.measurement", "sigma.measurement"),
        ("sigma2.level", "sigma.level"),
        ("sigma2.trend", "sigma.trend"),
    ]:
        if src in sub.columns:
            sub[dst] = np.sqrt(np.maximum(pd.to_numeric(sub[src], errors="coerce"), 0.0))

    fixed_variants = {"fixed_uc", "fixed_uc_ucor", "fixed_uc_ucor_bias_uc_cor"}
    for site in sites:
        pkl_path = PREPROC_PATHS.get(site)
        if pkl_path is None or not pkl_path.exists():
            continue
        dataset = gp.read_pkl(pkl_path)
        for pid, gdp in dataset.items():
            pid_str = str(pid)
            for var in VARIABLES:
                uc_col = f"{var}_uc"
                if uc_col not in gdp.data.columns:
                    continue
                sigma_1s = float((gdp.data[uc_col] * 0.5).mean())
                mask = (
                    (sub["site"] == site)
                    & (sub["pid"] == pid_str)
                    & (sub["variable"] == var)
                    & (sub["variant"].isin(fixed_variants))
                )
                if mask.any():
                    sub.loc[mask, "sigma.measurement"] = sigma_1s

    cols = [c for c in ["sigma.measurement", "sigma.level", "sigma.trend"] if c in sub.columns]
    if not cols:
        print("No sigma2.* columns found in params_json.")
        return

    sub["variable"] = pd.Categorical(sub["variable"], list(VARIABLES), ordered=True)
    tbl = sub.groupby(["variable", "model", "variant"], observed=False)[cols].mean().round(6)
    print(tbl)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assess 3.2 SSM fit summaries.")
    parser.add_argument("--sites", nargs="+", default=list(SITES), choices=list(SITES))
    parser.add_argument("--run-id", default=None, help="Run ID under runs/<run_id>/fits.")
    parser.add_argument("--optimizer", default=None, help="Override optimizer selection.")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    layout = RunLayout(run_id=args.run_id) if args.run_id else RunLayout()
    raw_df = load_summaries(layout.fits_dir, sites=args.sites)
    ok_df = step1_integrity(raw_df)
    opt = step2_optimizer(ok_df, selected_optimizer=args.optimizer)
    step3_model_family(ok_df, opt)
    step4_uncertainty(ok_df, opt, show_plots=not args.no_plots)
    step5_sigma(ok_df, opt, sites=args.sites)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
python -c "import sys; from pathlib import Path; import importlib.util; repo = Path('.').resolve(); pblh = (repo / 'apps/pblh_unc_v1').resolve(); sys.path[:0] = [str(repo), str(pblh)]; spec = importlib.util.spec_from_file_location('mle_assess', pblh / '3.3_ssm_mle_assessment.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); pre_dir = pblh / 'cache/preprocessed_three_test'; mod.PREPROC_PATHS.update({s: pre_dir / p.name for s, p in mod.PREPROC_PATHS.items()}); layout = mod.RunLayout(run_id='three_test'); raw_df = mod.load_summaries(layout.fits_dir, sites=mod.SITES); ok_df = mod.step1_integrity(raw_df); opt = mod.step2_optimizer(ok_df); mod.step3_model_family(ok_df, opt); mod.step4_uncertainty(ok_df, opt, show_plots=False); mod.step5_sigma(ok_df, opt, sites=mod.SITES)"
"""