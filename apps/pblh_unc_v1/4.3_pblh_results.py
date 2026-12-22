from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PBLH_ROOT = Path(r"apps\pblh_unc_v1\outputs\4.2_pblh_methods")
OUT_ROOT = Path(r"apps\pblh_unc_v1\outputs\4.3_pblh_ensemble_agg")

SITES = ["HKO", "LAU", "LIN"]
PBLH_METHODS = ["pblh_pm", "pblh_theta", "pblh_rh", "pblh_Ri"]

# Optional filters (None -> keep all present in parquet)
OPTIMIZERS: list[str] | None = None  # e.g. ["powell"]
MODEL_FAMILIES: list[str] | None = None  # e.g. ["LLT"]
VARIANTS: list[str] | None = None  # e.g. ["fixed_uc"]

# Bin width (meters) for estimating the mode of continuous PBLH draws
MODE_BIN_WIDTH_M = 50.0

SAVE_TABLES = True
SHOW_PLOTS = True


def _binned_mode(values: np.ndarray, bin_width: float = MODE_BIN_WIDTH_M) -> float:
    """Estimate the mode of continuous PBLH draws using histogram bin centers."""
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return np.nan
    if valid.size == 1 or bin_width <= 0:
        return float(valid[0])

    lo = np.floor(valid.min() / bin_width) * bin_width
    hi = np.ceil(valid.max() / bin_width) * bin_width + bin_width
    edges = np.arange(lo, hi + bin_width * 0.5, bin_width)
    if edges.size < 2:
        return float(np.median(valid))

    counts, edges = np.histogram(valid, bins=edges)
    best_idx = int(np.argmax(counts))
    return float(0.5 * (edges[best_idx] + edges[best_idx + 1]))


def load_pblh_results(
    pblh_root: Path = PBLH_ROOT,
    sites: list[str] = SITES,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for site in sites:
        path = pblh_root / site / "pblh_results.parquet"
        if not path.exists():
            print(f"[warn] Missing {path}, skipping.")
            continue
        df = pd.read_parquet(path)
        if "site" not in df.columns:
            df["site"] = site
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"No pblh_results.parquet files found under {pblh_root}")

    df = pd.concat(frames, ignore_index=True)
    df["pid"] = df["pid"].astype(str)
    if "status" in df.columns:
        df = df[df["status"] == "ok"].copy()

    if OPTIMIZERS is not None and "optimizer" in df.columns:
        df = df[df["optimizer"].isin(OPTIMIZERS)]
    if MODEL_FAMILIES is not None and "model_family" in df.columns:
        df = df[df["model_family"].isin(MODEL_FAMILIES)]
    if VARIANTS is not None and "variant" in df.columns:
        df = df[df["variant"].isin(VARIANTS)]

    return df.reset_index(drop=True)


def compute_ensemble_stats(
    df: pd.DataFrame,
    bin_width: float = MODE_BIN_WIDTH_M,
) -> pd.DataFrame:
    """Aggregate per-(site, pid, optimizer, model_family, variant, method) sim stats."""
    sim_df = df[df["source"] == "sim"].copy()
    if sim_df.empty:
        raise ValueError("No simulation ('source == \"sim\"') rows found.")

    obs_df = (
        df[df["source"] == "obs"][["site", "pid", *PBLH_METHODS]]
        .drop_duplicates(subset=["site", "pid"])
        .melt(id_vars=["site", "pid"], var_name="method", value_name="obs_pblh")
    )

    sm_df = (
        df[df["source"] == "smoothed"][
            ["site", "pid", "optimizer", "model_family", "variant", *PBLH_METHODS]
        ]
        .melt(
            id_vars=["site", "pid", "optimizer", "model_family", "variant"],
            var_name="method",
            value_name="smoothed_pblh",
        )
    )

    sim_long = sim_df.melt(
        id_vars=["site", "pid", "optimizer", "model_family", "variant", "sim_idx"],
        value_vars=PBLH_METHODS,
        var_name="method",
        value_name="sim_pblh",
    )
    sim_long["sim_pblh"] = pd.to_numeric(sim_long["sim_pblh"], errors="coerce")

    group_cols = ["site", "pid", "optimizer", "model_family", "variant", "method"]
    agg = (
        sim_long.groupby(group_cols, dropna=False)["sim_pblh"]
        .agg(
            n_sim=lambda s: int(np.isfinite(s).sum()),
            ens_mean="mean",
            ens_median="median",
            ens_mode=lambda s: _binned_mode(s.to_numpy(dtype=float), bin_width=bin_width),
            ens_std="std",
            ens_q025=lambda s: float(np.nanpercentile(s, 2.5)) if np.isfinite(s).any() else np.nan,
            ens_q975=lambda s: float(np.nanpercentile(s, 97.5)) if np.isfinite(s).any() else np.nan,
        )
        .reset_index()
    )

    merged = agg.merge(obs_df, on=["site", "pid", "method"], how="left")
    merged = merged.merge(
        sm_df,
        on=["site", "pid", "optimizer", "model_family", "variant", "method"],
        how="left",
    )
    merged["mean_minus_median"] = merged["ens_mean"] - merged["ens_median"]
    merged["mode_minus_median"] = merged["ens_mode"] - merged["ens_median"]
    merged["mean_minus_mode"] = merged["ens_mean"] - merged["ens_mode"]
    return merged


def summarize_central_tendencies(per_pid: pd.DataFrame) -> pd.DataFrame:
    """Compare ensemble mean, median, and binned mode across configs and methods."""
    cols = [
        "ens_mean",
        "ens_median",
        "ens_mode",
        "mean_minus_median",
        "mode_minus_median",
        "mean_minus_mode",
    ]
    tbl = (
        per_pid.groupby(["method", "model_family", "variant", "optimizer"], dropna=False)[cols]
        .agg(["mean", "median"])
        .round(2)
    )
    return tbl


def plot_central_tendency_comparison(per_pid: pd.DataFrame) -> None:
    melted = per_pid.melt(
        id_vars=["site", "pid", "method", "model_family", "variant", "optimizer"],
        value_vars=["ens_mean", "ens_median", "ens_mode"],
        var_name="estimator",
        value_name="pblh_m",
    )
    melted["estimator"] = melted["estimator"].map({
        "ens_mean": "Mean",
        "ens_median": "Median",
        "ens_mode": f"Mode ({MODE_BIN_WIDTH_M:.0f}m bins)",
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.boxplot(
        data=melted,
        x="method",
        y="pblh_m",
        hue="estimator",
        ax=axes[0],
    )
    axes[0].set_title("Ensemble Central Tendency by PBLH Method")
    axes[0].set_ylabel("PBLH [m]")
    axes[0].grid(axis="y", alpha=0.3)

    diff_melted = per_pid.melt(
        id_vars=["method"],
        value_vars=["mean_minus_median", "mode_minus_median", "mean_minus_mode"],
        var_name="diff_type",
        value_name="diff_m",
    )
    sns.boxplot(data=diff_melted, x="method", y="diff_m", hue="diff_type", ax=axes[1])
    axes[1].axhline(0.0, color="k", ls="--", lw=1)
    axes[1].set_title("Pairwise Differences Between Estimators")
    axes[1].set_ylabel("Difference [m]")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()
    plt.close(fig)


def run_aggregation() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_df = load_pblh_results()
    per_pid = compute_ensemble_stats(raw_df, bin_width=MODE_BIN_WIDTH_M)
    summary_tbl = summarize_central_tendencies(per_pid)

    print("\n=== ENSEMBLE MEAN / MEDIAN / MODE COMPARISON ===")
    print(summary_tbl.to_string())

    if SAVE_TABLES:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        per_pid.to_parquet(OUT_ROOT / "ensemble_stats_per_pid.parquet", index=False)
        summary_tbl.to_csv(OUT_ROOT / "central_tendency_summary.csv")
        print(f"\nSaved outputs to {OUT_ROOT}")

    if SHOW_PLOTS:
        plot_central_tendency_comparison(per_pid)

    return per_pid, summary_tbl


if __name__ == "__main__":
    run_aggregation()