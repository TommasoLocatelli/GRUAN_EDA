"""
Post-preprocessing quality check and launch summary across HKO, LAU, and LIN:
- Print available columns in `gdp.data`
- Print min and max of `theta_v` and `wvmr_mass` variables and uncertainties
- Summarize launches by time of day, season, and local hour
- Plot stacked bar charts for day/night and seasonal distributions
"""

from collections import Counter
from pathlib import Path
import gruanpy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tqdm

PATHS = {
    "HKO": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_HKO_preprocessed.pkl"),
    "LAU": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LAU_preprocessed.pkl"),
    "LIN": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LIN_preprocessed.pkl"),
}

THETA_COLS = ["theta_v", "theta_v_uc_ucor", "theta_v_uc_cor", "theta_v_uc"]
WVMR_COLS = ["wvmr_mass", "wvmr_mass_uc_ucor", "wvmr_mass_uc_cor", "wvmr_mass_uc"]
SITE_ORDER = ["LIN", "HKO", "LAU"]
DN_CATEGORIES = ["daytime", "nighttime"]
SEASON_CATEGORIES = ["winter", "spring", "summer", "autumn"]


def load_preprocessed_sites(paths: dict[str, Path] = PATHS) -> dict[str, dict]:
    """Load preprocessed site datasets keyed by profile ID (pid)."""
    return {site: gp.read_pkl(path) for site, path in paths.items()}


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


def _resolve_columns(df: pd.DataFrame, target_cols: list[str], fallback_cols: list[str] | None = None) -> list[str]:
    """Return columns present in `df` from `target_cols`, or `fallback_cols` if none match."""
    present = [c for c in target_cols if c in df.columns]
    if present:
        return present
    if fallback_cols:
        return [c for c in fallback_cols if c in df.columns]
    return []


def check_columns_minmax(
    sites: dict[str, dict],
    cols: list[str],
    fallback_cols: list[str] | None = None,
    label: str = "COLUMNS",
) -> pd.DataFrame:
    """Compute overall min and max across all sites and profiles for given columns."""
    var_order: list[str] = []
    for dataset in sites.values():
        for gdp in dataset.values():
            for col in _resolve_columns(gdp.data, cols, fallback_cols):
                if col not in var_order:
                    var_order.append(col)

    rows = []
    for col in var_order:
        overall_min = np.inf
        overall_max = -np.inf

        for dataset in tqdm.tqdm(sites.values(), desc=f"Min/Max ({col})"):
            for gdp in dataset.values():
                if col not in gdp.data.columns:
                    continue
                s = pd.to_numeric(gdp.data[col], errors="coerce").dropna()
                if not s.empty:
                    overall_min = min(overall_min, float(s.min()))
                    overall_max = max(overall_max, float(s.max()))

        rows.append({
            "variable": col,
            "min": overall_min if np.isfinite(overall_min) else np.nan,
            "max": overall_max if np.isfinite(overall_max) else np.nan,
        })

    df_out = pd.DataFrame(rows).set_index("variable") if rows else pd.DataFrame(columns=["min", "max"])
    print(f"\n=== {label} MIN & MAX ===")
    print(df_out.to_string(float_format=lambda x: f"{x:.6f}"))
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


def prepare_stacked(counter_dicts: list[Counter], categories: list[str]) -> np.ndarray:
    """Build a (n_sites, n_categories) count array aligned to `categories`."""
    return np.array(
        [[counter.get(cat, 0) for cat in categories] for counter in counter_dicts],
        dtype=float,
    )


def plot_launch_distributions(
    site_summaries: dict[str, tuple[Counter, Counter, Counter]],
    site_order: list[str] = SITE_ORDER,
) -> None:
    """Plot stacked bar charts of daytime/nighttime and seasonal profile counts."""
    ordered_sites = [s for s in site_order if s in site_summaries]
    dn_stacked = prepare_stacked(
        [site_summaries[s][0] for s in ordered_sites], DN_CATEGORIES
    )
    season_stacked = prepare_stacked(
        [site_summaries[s][1] for s in ordered_sites], SEASON_CATEGORIES
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Left panel: daytime vs nighttime
    ax = axes[0]
    bottom = np.zeros(len(ordered_sites))
    colors_dn = ["#1f77b4", "#ff7f0e"]
    for i, cat in enumerate(DN_CATEGORIES):
        ax.bar(
            ordered_sites,
            dn_stacked[:, i],
            bottom=bottom,
            label=cat,
            color=colors_dn[i],
        )
        bottom += dn_stacked[:, i]

    ax.set_ylabel("Number of profiles")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)

    # Right panel: seasons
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

    plt.tight_layout()
    plt.subplots_adjust(
        top=0.775,
        bottom=0.10,
        left=0.10,
        right=0.95,
        hspace=0.20,
        wspace=0.25,
    )
    plt.show()


if __name__ == "__main__":
    sites = load_preprocessed_sites(PATHS)
    print_gdp_columns(sites)

    check_columns_minmax(
        sites,
        cols=THETA_COLS,
        fallback_cols=["theta", "theta_uc"],
        label="THETA_V",
    )
    check_columns_minmax(
        sites,
        cols=WVMR_COLS,
        label="WVMR_MASS",
    )

    site_summaries = {
        site_key: analyze_site(dataset, site_key)
        for site_key, dataset in sites.items()
    }
    plot_launch_distributions(site_summaries, site_order=SITE_ORDER)