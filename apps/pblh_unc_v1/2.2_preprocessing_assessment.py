"""Post-preprocessing QC check and launch summary across HKO, LAU, and LIN."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tqdm

import gruanpy as gp
from config import PREPROC_PATHS, RunLayout, SITE_ORDER, SITES

DN_CATEGORIES: list[str] = ["daytime", "nighttime"]
SEASON_CATEGORIES: list[str] = ["winter", "spring", "summer", "autumn"]


def load_preprocessed_sites(paths: dict[str, Path] = PREPROC_PATHS) -> dict[str, dict]:
    """Load preprocessed site datasets keyed by profile ID (pid)."""
    sites: dict[str, dict] = {}
    for site, path in paths.items():
        if path.exists():
            sites[site] = gp.read_pkl(path)
    return sites


def print_gdp_columns(sites: dict[str, dict]) -> None:
    """Print `gdp.data` columns for each site (using a sample profile)."""
    print("\n=== GDP.DATA COLUMNS PER SITE ===")
    for site, dataset in sites.items():
        if not dataset:
            print(f"{site}: (empty)")
            continue
        first_pid, first_gdp = next(iter(dataset.items()))
        cols = list(first_gdp.data.columns)
        print(f"{site} (sample pid={first_pid}, {len(cols)} cols): {cols}")


def _collect_all_columns(
    sites: dict[str, dict], exclude_cols: set[str] | None = None
) -> list[str]:
    """Collect all column names present across `gdp.data` in first-seen order."""
    excluded = exclude_cols or set()
    ordered: list[str] = []
    for dataset in sites.values():
        for gdp in dataset.values():
            for col in gdp.data.columns:
                if col not in excluded and col not in ordered:
                    ordered.append(col)
    return ordered


def check_all_variables_minmax(
    sites: dict[str, dict],
    exclude_cols: set[str] | None = None,
) -> pd.DataFrame:
    """Compute overall min, max, and NaN count across all sites and profiles."""
    var_order = _collect_all_columns(sites, exclude_cols=exclude_cols)
    rows = []

    for col in tqdm.tqdm(var_order, desc="Min/Max & NaN count"):
        overall_min = np.inf
        overall_max = -np.inf
        non_null_count = 0
        nan_count = 0

        for dataset in sites.values():
            for gdp in dataset.values():
                if col not in gdp.data.columns:
                    continue
                num_s = pd.to_numeric(gdp.data[col], errors="coerce")
                nan_count += int(num_s.isna().sum())
                valid_s = num_s.dropna()
                if not valid_s.empty:
                    non_null_count += int(valid_s.size)
                    overall_min = min(overall_min, float(valid_s.min()))
                    overall_max = max(overall_max, float(valid_s.max()))

        rows.append({
            "variable": col,
            "non_null_samples": non_null_count,
            "nan_count": nan_count,
            "min": overall_min if np.isfinite(overall_min) else np.nan,
            "max": overall_max if np.isfinite(overall_max) else np.nan,
        })

    df_out = (
        pd.DataFrame(rows).set_index("variable")
        if rows
        else pd.DataFrame(columns=["non_null_samples", "nan_count", "min", "max"])
    )
    print("\n=== ALL VARIABLES MIN, MAX & NAN COUNT ===")
    print(df_out.to_string(float_format=lambda x: f"{x:.6g}"))
    return df_out


def analyze_site(dataset: dict, site_key: str) -> tuple[Counter, Counter, Counter]:
    """Count launches by time of day, local season, and local hour for one site."""
    day_night: Counter = Counter()
    seasons: Counter = Counter()
    hours: Counter = Counter()

    for _, gdp in dataset.items():
        utc = gp.get_utc_time(gdp)
        local = gp.to_local_time(utc, site_key)

        dn = gp.get_time_of_day(gdp)
        ss = gp.classify_season(local, site_key)
        hh = local.hour

        day_night[dn] += 1
        seasons[ss] += 1
        hours[hh] += 1

    return day_night, seasons, hours


def print_launch_summary(
    site_summaries: dict[str, tuple[Counter, Counter, Counter]],
    site_order: list[str] = SITE_ORDER,
) -> None:
    """Print launch counts by time of day, season, and local hour for each site."""
    ordered_sites = [s for s in site_order if s in site_summaries]
    print("\n=== LAUNCH SUMMARY BY SITE ===")
    for site in ordered_sites:
        dn, seasons, hours = site_summaries[site]
        total = sum(dn.values())
        dn_str = ", ".join(f"{k}: {dn.get(k, 0)}" for k in DN_CATEGORIES)
        extra_dn = {k: v for k, v in dn.items() if k not in DN_CATEGORIES}
        if extra_dn:
            dn_str += ", " + ", ".join(f"{k}: {v}" for k, v in extra_dn.items())

        season_str = ", ".join(f"{k}: {seasons.get(k, 0)}" for k in SEASON_CATEGORIES)
        hour_str = ", ".join(f"{h:02d}h: {hours[h]}" for h in sorted(hours))

        print(f"\n[{site}] Total profiles: {total}")
        print(f"  Time of day : {dn_str}")
        print(f"  Season      : {season_str}")
        print(f"  Local hours : {hour_str}")


def prepare_stacked(counter_dicts: list[Counter], categories: list[str]) -> np.ndarray:
    """Build a (n_sites, n_categories) count array aligned to `categories`."""
    return np.array(
        [[counter.get(cat, 0) for cat in categories] for counter in counter_dicts],
        dtype=float,
    )


def plot_launch_distributions(
    site_summaries: dict[str, tuple[Counter, Counter, Counter]],
    site_order: list[str] = SITE_ORDER,
    save_path: Path | None = None,
    show: bool = True,
) -> None:
    """Plot stacked bar charts of daytime/nighttime and seasonal profile counts."""
    ordered_sites = [s for s in site_order if s in site_summaries]
    if not ordered_sites:
        return

    dn_stacked = prepare_stacked(
        [site_summaries[s][0] for s in ordered_sites], DN_CATEGORIES
    )
    season_stacked = prepare_stacked(
        [site_summaries[s][1] for s in ordered_sites], SEASON_CATEGORIES
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    ax = axes[0]
    bottom = np.zeros(len(ordered_sites))
    colors_dn = ["#1f77b4", "#ff7f0e"]
    for i, cat in enumerate(DN_CATEGORIES):
        ax.bar(ordered_sites, dn_stacked[:, i], bottom=bottom, label=cat, color=colors_dn[i])
        bottom += dn_stacked[:, i]
    ax.set_ylabel("Number of profiles")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)

    ax = axes[1]
    bottom = np.zeros(len(ordered_sites))
    colors_season = ["#2ca02c", "#d62728", "#8c564b", "#17becf"]
    for i, cat in enumerate(SEASON_CATEGORIES):
        ax.bar(
            ordered_sites,
            season_stacked[:, i],
            bottom=bottom,
            label=cat,
            color=colors_season[i],
        )
        bottom += season_stacked[:, i]
    ax.set_ylabel("")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)

    fig.tight_layout()
    fig.subplots_adjust(
        top=0.775, bottom=0.10, left=0.10, right=0.95, hspace=0.20, wspace=0.25
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)

    if show:
        plt.show()
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assess preprocessed GRUAN datasets.")
    parser.add_argument("--sites", nargs="+", default=SITES, choices=SITES)
    parser.add_argument("--run-id", default=None, help="Run ID under runs/<run_id>/assessments.")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    layout = RunLayout(run_id=args.run_id) if args.run_id else RunLayout()
    out_dir = layout.assessments_dir

    selected_paths = {site: PREPROC_PATHS[site] for site in args.sites}
    sites = load_preprocessed_sites(selected_paths)
    if not sites:
        print("No preprocessed pickles found; run 2.1_preprocessing.py first.")
        return 1

    print_gdp_columns(sites)
    summary_df = check_all_variables_minmax(sites, exclude_cols={"time"})
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "2.2_variable_summary.csv")

    site_summaries = {
        site_key: analyze_site(dataset, site_key)
        for site_key, dataset in sites.items()
    }
    print_launch_summary(site_summaries, site_order=SITE_ORDER)
    plot_launch_distributions(
        site_summaries,
        site_order=SITE_ORDER,
        save_path=layout.report_dir("2.2_preprocessing_assessment") / "launch_distributions.png",
        show=not args.no_plots,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

    three_test="""
python -c "import sys; from pathlib import Path; import importlib.util; pblh = Path('apps/pblh_unc_v1').resolve(); sys.path.insert(0, str(pblh)); spec = importlib.util.spec_from_file_location('pre_assess', pblh / '2.2_preprocessing_assessment.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); pre_dir = pblh / 'cache/preprocessed_three_test'; paths = {s: pre_dir / p.name for s, p in mod.PREPROC_PATHS.items()}; sites = mod.load_preprocessed_sites(paths); mod.print_gdp_columns(sites); tbl = mod.check_all_variables_minmax(sites, exclude_cols={'time'}); layout = mod.RunLayout(run_id='three_test'); layout.assessments_dir.mkdir(parents=True, exist_ok=True); tbl.to_csv(layout.assessments_dir / '2.2_variable_summary.csv'); sums = {s: mod.analyze_site(ds, s) for s, ds in sites.items()}; mod.print_launch_summary(sums, site_order=mod.SITE_ORDER); mod.plot_launch_distributions(sums, site_order=mod.SITE_ORDER, save_path=layout.report_dir('2.2_preprocessing_assessment') / 'launch_distributions.png', show=False)"
    """

    full_run="""
$env:PYTHONPATH = "apps\pblh_unc_v1"
python apps\pblh_unc_v1\2.2_preprocessing_assessment.py --run-id full --no-plots
"""