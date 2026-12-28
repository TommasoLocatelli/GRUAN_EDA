"""Aggregate PBLH ensemble distributions (mean, median, binned mode) across sites and runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import PBLH_METHODS, RunLayout, SITES

MODE_BIN_WIDTH_M = 50.0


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
    pblh_root: Path,
    sites: list[str] = SITES,
    optimizers: list[str] | None = None,
    model_families: list[str] | None = None,
    variants: list[str] | None = None,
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

    if optimizers is not None and "optimizer" in df.columns:
        df = df[df["optimizer"].isin(optimizers)]
    if model_families is not None and "model_family" in df.columns:
        df = df[df["model_family"].isin(model_families)]
    if variants is not None and "variant" in df.columns:
        df = df[df["variant"].isin(variants)]

    return df.reset_index(drop=True)


def compute_ensemble_stats(
    df: pd.DataFrame,
    bin_width: float = MODE_BIN_WIDTH_M,
) -> pd.DataFrame:
    """Aggregate per-(site, pid, optimizer, model_family, variant, method) sim stats."""
    sim_df = df[df["source"] == "sim"].copy()
    if sim_df.empty:
        raise ValueError('No simulation ("source == \'sim\'") rows found.')

    methods = [m for m in PBLH_METHODS if m in df.columns]
    if not methods:
        raise ValueError("No PBLH method columns found in results.")

    obs_df = (
        df[df["source"] == "obs"][["site", "pid", *methods]]
        .drop_duplicates(subset=["site", "pid"])
        .melt(id_vars=["site", "pid"], var_name="method", value_name="obs_pblh")
    )

    sm_df = (
        df[df["source"] == "smoothed"][
            ["site", "pid", "optimizer", "model_family", "variant", *methods]
        ]
        .melt(
            id_vars=["site", "pid", "optimizer", "model_family", "variant"],
            var_name="method",
            value_name="smoothed_pblh",
        )
    )

    sim_long = sim_df.melt(
        id_vars=["site", "pid", "optimizer", "model_family", "variant", "sim_idx"],
        value_vars=methods,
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
    return (
        per_pid.groupby(["method", "model_family", "variant", "optimizer"], dropna=False)[cols]
        .agg(["mean", "median"])
        .round(2)
    )


def plot_central_tendency_comparison(
    per_pid: pd.DataFrame,
    bin_width: float = MODE_BIN_WIDTH_M,
    save_path: Path | None = None,
    show: bool = True,
) -> None:
    melted = per_pid.melt(
        id_vars=["site", "pid", "method", "model_family", "variant", "optimizer"],
        value_vars=["ens_mean", "ens_median", "ens_mode"],
        var_name="estimator",
        value_name="pblh_m",
    )
    melted["estimator"] = melted["estimator"].map({
        "ens_mean": "Mean",
        "ens_median": "Median",
        "ens_mode": f"Mode ({bin_width:.0f}m bins)",
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.boxplot(data=melted, x="method", y="pblh_m", hue="estimator", ax=axes[0])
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

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate PBLH ensemble distributions.")
    parser.add_argument("--sites", nargs="+", default=list(SITES), choices=list(SITES))
    parser.add_argument("--run-id", default=None, help="Run ID under runs/<run_id>/.")
    parser.add_argument("--optimizers", nargs="+", default=None)
    parser.add_argument("--model-families", nargs="+", default=None)
    parser.add_argument("--variants", nargs="+", default=None)
    parser.add_argument("--bin-width", type=float, default=MODE_BIN_WIDTH_M)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    layout = RunLayout(run_id=args.run_id) if args.run_id else RunLayout()
    out_dir = layout.assessments_dir / "4.3_pblh_ensemble_agg"

    raw_df = load_pblh_results(
        pblh_root=layout.pblh_dir,
        sites=args.sites,
        optimizers=args.optimizers,
        model_families=args.model_families,
        variants=args.variants,
    )
    per_pid = compute_ensemble_stats(raw_df, bin_width=args.bin_width)
    summary_tbl = summarize_central_tendencies(per_pid)

    print("\n=== ENSEMBLE MEAN / MEDIAN / MODE COMPARISON ===")
    print(summary_tbl.to_string())

    if not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)
        per_pid.to_parquet(out_dir / "ensemble_stats_per_pid.parquet", index=False)
        summary_tbl.to_csv(out_dir / "central_tendency_summary.csv")
        print(f"\nSaved outputs to {out_dir}")

    plot_central_tendency_comparison(
        per_pid,
        bin_width=args.bin_width,
        save_path=None if args.no_save else layout.report_dir("4.3_pblh_results") / "central_tendency.png",
        show=not args.no_plots,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
python -c "import sys; from pathlib import Path; import importlib.util; pblh = Path('apps/pblh_unc_v1').resolve(); sys.path.insert(0, str(pblh)); spec = importlib.util.spec_from_file_location('pblh_res', pblh / '4.3_pblh_results.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); raise SystemExit(mod.main(['--run-id', 'three_test', '--no-plots']))"
"""