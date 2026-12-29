"""Plot example GRUAN temperature uncertainty components and zoomed 2-sigma ellipses."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

import gruanpy as gp
from gruanpy.plots.color_map import map_labels_to_colors
from config import RAW_PKL_PATHS, SITES

DOTS_SIZE = 25
LOWERBOUND = 1800.0
UPPERBOUND = 2000.0

COMP_COLS = ["temp_uc_ucor", "temp_uc_scor", "temp_uc_tcor", "temp_uc"]
COLORS = ["#55A868", "#C44E52", "#8172B3", "#222222"]
MAP_LABELS = {
    "temp_uc_ucor": "Uncorrelated",
    "temp_uc_scor": "Spatially Correlated",
    "temp_uc_tcor": "Temporally Correlated",
    "temp_uc": "Combined",
}


def set_zoomed_xlim(ax, values, uncertainties, pad_frac: float = 0.1) -> None:
    """Set x-limits to fit values and half-widths of uncertainties in the zoomed band."""
    if len(values) == 0:
        return
    half_w = uncertainties / 2.0
    x_min = float((values - half_w).min())
    x_max = float((values + half_w).max())
    span = max(x_max - x_min, 1e-6)
    pad = span * pad_frac
    ax.set_xlim(x_min - pad, x_max + pad)


def _plot_ellipse_panel(
    ax,
    df,
    val_col: str,
    uc_col: str,
    xlabel: str,
    color_key: str,
    uc_color_key: str,
    legend_label: str,
    *,
    show_ylabel: bool = False,
) -> None:
    for val, alt, val_uc, alt_uc in zip(
        df[val_col], df["alt"], df[uc_col], df["alt_uc"]
    ):
        ellipse = Ellipse(
            (val, alt),
            val_uc,
            alt_uc,
            color=map_labels_to_colors[uc_color_key],
            alpha=0.3,
        )
        ax.add_patch(ellipse)

    proxy_uc = mpatches.Ellipse(
        (0, 0), 1, 1, color=map_labels_to_colors[uc_color_key], alpha=0.3
    )
    proxy_val = plt.Line2D(
        [0],
        [0],
        marker="o",
        linestyle="",
        color=map_labels_to_colors[color_key],
        markersize=6,
    )

    ax.scatter(df[val_col], df["alt"], color=map_labels_to_colors[color_key], s=DOTS_SIZE)
    ax.set_xlabel(xlabel)
    if show_ylabel:
        ax.set_ylabel("Altitude (m)")
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])
    ax.set_ylim(LOWERBOUND, UPPERBOUND)
    set_zoomed_xlim(ax, df[val_col].to_numpy(), df[uc_col].to_numpy())
    ax.grid(True)
    ax.legend(
        [proxy_val, proxy_uc],
        [legend_label, "2σ Combined Unc."],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )


def run_examples(pkl_path: Path, max_profiles: int | None = None) -> None:
    dataset = gp.read_pkl(pkl_path)
    items = list(dataset.items())
    if max_profiles is not None:
        items = items[:max_profiles]

    for pid, gdp in items:
        sub = (
            gdp.data[(gdp.data["alt"] > LOWERBOUND) & (gdp.data["alt"] <= UPPERBOUND)]
            .sort_values("alt")
            .iloc[::3]
        )
        plot_df = sub.dropna(subset=["alt", *COMP_COLS]).copy()
        if plot_df.empty:
            continue

        where = gdp.get_global_attr("g.Site.Name", "unknown")
        raw_when = str(gdp.get_global_attr("g.Measurement.StartTime", ""))
        when = raw_when[:16].replace("T", " ")

        y = plot_df["alt"].to_numpy()
        vals = [plot_df[col].to_numpy() for col in COMP_COLS]

        fig, ax = plt.subplots(figsize=(7, 6))
        for col, v, color in zip(COMP_COLS, vals, COLORS):
            is_combined = col == "temp_uc"
            ax.plot(
                v,
                y,
                color=color,
                linewidth=3,
                linestyle="solid",
                zorder=4 if is_combined else 2,
                label=MAP_LABELS[col],
            )

        ax.set_ylabel("Altitude (m)")
        ax.set_xlabel("2σ Temp. Uncertainties (K)")
        ax.set_xlim(left=0)
        ax.set_ylim(LOWERBOUND, UPPERBOUND)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)
        fig.subplots_adjust(top=0.82)
        print(pid, where, when)
        plt.show()
        plt.close(fig)

        alt_margin = max((UPPERBOUND - LOWERBOUND) * 0.05, 5.0)
        zoom_df = (
            gdp.data[
                (gdp.data["alt"] >= LOWERBOUND - alt_margin)
                & (gdp.data["alt"] <= UPPERBOUND + alt_margin)
            ]
            .sort_values("alt")
            .iloc[::3]
        )
        if zoom_df.empty:
            continue

        fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
        _plot_ellipse_panel(
            axes[0],
            zoom_df,
            "temp",
            "temp_uc",
            "Temperature (K)",
            "temp",
            "temp_uc",
            "Temperature",
            show_ylabel=True,
        )
        _plot_ellipse_panel(
            axes[1],
            zoom_df,
            "rh",
            "rh_uc",
            "Relative Humidity (%)",
            "rh",
            "rh_uc",
            "RH",
        )
        _plot_ellipse_panel(
            axes[2],
            zoom_df,
            "wzon",
            "wzon_uc",
            "Zonal Wind Speed (m/s)",
            "uspeed",
            "uspeed_uc",
            "Wind speed",
        )
        fig.tight_layout()
        fig.subplots_adjust(
            top=0.775, bottom=0.10, left=0.10, right=0.95, hspace=0.20, wspace=0.25
        )
        plt.show()
        plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect GRUAN temperature uncertainty plots.")
    parser.add_argument("--site", default="LIN", choices=SITES)
    parser.add_argument("--max-profiles", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_examples(RAW_PKL_PATHS[args.site], max_profiles=args.max_profiles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

    three_test="""
    python -c "import sys; from pathlib import Path; import importlib.util; sys.path.insert(0, str(Path('apps/pblh_unc_v1').resolve())); spec = importlib.util.spec_from_file_location('gdp_ex', 'apps/pblh_unc_v1/1.2_gdp_example.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); mod.run_examples(Path('apps/pblh_unc_v1/cache/raw_pickles_three_test/gdp_2024_LIN-RS-01.pkl'), max_profiles=3)"
    """

    full_run="""
    python -c "import sys; from pathlib import Path; import importlib.util; pblh = Path('apps/pblh_unc_v1').resolve(); sys.path.insert(0, str(pblh)); spec = importlib.util.spec_from_file_location('gdp_ex', pblh / '1.2_gdp_example.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); mod.run_examples(pblh / 'cache/raw_pickles/gdp_2024_LIN-RS-01.pkl', max_profiles=3)"
    """