import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import gruanpy as gp
import matplotlib.patches as mpatches
from gruanpy.plots.color_map import map_labels_to_colors

DOTS_SIZE = 25

paths = [
    r"apps\pblh_unc_v1\pkls\gdp_2024_HKO-RS-01.pkl",
    r"apps\pblh_unc_v1\pkls\gdp_2024_LAU-RS-02.pkl",
    r"apps\pblh_unc_v1\pkls\gdp_2024_LIN-RS-01.pkl",
]

LOWERBOUND, UPPERBOUND = 1800, 2000
comp_cols = ["temp_uc_ucor", "temp_uc_scor", "temp_uc_tcor", "temp_uc"]
colors = ["#55A868", "#C44E52", "#8172B3", "#222222"]
labels = ["temp_uc_ucor", "temp_uc_scor", "temp_uc_tcor", "temp_uc"]
map_labels = {
    "temp_uc_ucor": "Uncorrelated",
    "temp_uc_scor": "Spatially Correlated",
    "temp_uc_tcor": "Temporally Correlated",
    "temp_uc": "Combined",
}


def set_zoomed_xlim(ax, values, uncertainties, pad_frac=0.1):
    """Set x-limits to fit values and half-widths of uncertainties in the zoomed band."""
    if len(values) == 0:
        return
    half_w = uncertainties / 2.0
    x_min = float((values - half_w).min())
    x_max = float((values + half_w).max())
    span = max(x_max - x_min, 1e-6)
    pad = span * pad_frac
    ax.set_xlim(x_min - pad, x_max + pad)


dataset = gp.read_pkl(paths[2])

for pid, gdp in dataset.items():

    sub = (
        gdp.data[(gdp.data["alt"] > LOWERBOUND) & (gdp.data["alt"] <= UPPERBOUND)]
        .sort_values("alt")
        .iloc[::3]
    )

    plot_df = sub.dropna(subset=["alt", *comp_cols]).copy()
    if plot_df.empty:
        continue

    where = gdp.global_attrs[gdp.global_attrs["Attribute"] == "g.Site.Name"]["Value"].values[0]
    raw_when = str(
        gdp.global_attrs[gdp.global_attrs["Attribute"] == "g.Measurement.StartTime"]["Value"].values[0]
    )
    when = raw_when[:16].replace("T", " ")

    y = plot_df["alt"].to_numpy()
    vals = [plot_df[col].to_numpy() for col in comp_cols]

    fig, ax = plt.subplots(figsize=(7, 6))

    for col, v, color in zip(labels, vals, colors):
        is_combined = col == "temp_uc"
        ax.plot(
            v,
            y,
            color=color,
            linewidth=3,
            linestyle="solid",
            zorder=4 if is_combined else 2,
            label=map_labels[col],
        )

    ax.set_ylabel("Altitude (m)")
    ax.set_xlabel("2σ Temp. Uncertainties (K)")
    ax.set_xlim(left=0)
    ax.set_ylim(LOWERBOUND, UPPERBOUND)
    # ax.set_title(f"Vertical Temperature Uncertainty Components — {where} ({when})", pad=38)
    ax.grid(True, linestyle="--", alpha=0.4)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
    )

    fig.subplots_adjust(top=0.82)
    print(where, when)
    plt.show()

    # Filter sounding data to the zoomed altitude band (plus small buffer for boundary ellipses)
    alt_margin = max((UPPERBOUND - LOWERBOUND) * 0.05, 5.0)
    zoom_df = gdp.data[
        (gdp.data["alt"] >= LOWERBOUND - alt_margin)
        & (gdp.data["alt"] <= UPPERBOUND + alt_margin)
    ]

    # ---------------------------------------------------------
    # 1) TEMPERATURE
    # ---------------------------------------------------------
    
    zoom_df = zoom_df[zoom_df.index % 3==0]
    ax1 = plt.subplot(1, 3, 1)
    for t, a, t_uc, a_uc in zip(
        zoom_df["temp"], zoom_df["alt"], zoom_df["temp_uc"], zoom_df["alt_uc"]
    ):
        ellip = Ellipse(
            (t, a), t_uc, a_uc, color=map_labels_to_colors["temp_uc"], alpha=0.3
        )
        ax1.add_patch(ellip)

    proxy_temp_uc = mpatches.Ellipse(
        (0, 0), 1, 1, color=map_labels_to_colors["temp_uc"], alpha=0.3
    )
    proxy_temp = plt.Line2D(
        [0], [0], marker="o", linestyle="", color=map_labels_to_colors["temp"], markersize=6
    )

    ax1.scatter(zoom_df["temp"], zoom_df["alt"], color=map_labels_to_colors["temp"], s=DOTS_SIZE)
    ax1.set_xlabel("Temperature (K)")
    ax1.set_ylabel("Altitude (m)")
    ax1.set_ylim(LOWERBOUND, UPPERBOUND)
    set_zoomed_xlim(ax1, zoom_df["temp"].to_numpy(), zoom_df["temp_uc"].to_numpy())
    ax1.grid(True)
    ax1.legend(
        [proxy_temp, proxy_temp_uc],
        ["Temperature", "2σ Combined Unc."],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )

    # ---------------------------------------------------------
    # 2) RELATIVE HUMIDITY
    # ---------------------------------------------------------
    ax2 = plt.subplot(1, 3, 2)
    for rh, a, rh_uc, a_uc in zip(
        zoom_df["rh"], zoom_df["alt"], zoom_df["rh_uc"], zoom_df["alt_uc"]
    ):
        ellip = Ellipse(
            (rh, a), rh_uc, a_uc, color=map_labels_to_colors["rh_uc"], alpha=0.3
        )
        ax2.add_patch(ellip)

    proxy_rh_uc = mpatches.Ellipse(
        (0, 0), 1, 1, color=map_labels_to_colors["rh_uc"], alpha=0.3
    )
    proxy_rh = plt.Line2D(
        [0], [0], marker="o", linestyle="", color=map_labels_to_colors["rh"], markersize=6
    )

    ax2.scatter(zoom_df["rh"], zoom_df["alt"], color=map_labels_to_colors["rh"], s=DOTS_SIZE)
    ax2.set_xlabel("Relative Humidity (%)")
    ax2.set_ylabel("")
    ax2.set_yticklabels([])
    ax2.set_ylim(LOWERBOUND, UPPERBOUND)
    set_zoomed_xlim(ax2, zoom_df["rh"].to_numpy(), zoom_df["rh_uc"].to_numpy())
    ax2.grid(True)
    ax2.legend(
        [proxy_rh, proxy_rh_uc],
        ["RH", "2σ Combined Unc."],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )

    # ---------------------------------------------------------
    # 3) WIND SPEED
    # ---------------------------------------------------------
    ax3 = plt.subplot(1, 3, 3)
    for ws, a, ws_uc, a_uc in zip(
        zoom_df["wzon"], zoom_df["alt"], zoom_df["wzon_uc"], zoom_df["alt_uc"]
    ):
        ellip = Ellipse(
            (ws, a), ws_uc, a_uc, color=map_labels_to_colors["uspeed_uc"], alpha=0.3
        )
        ax3.add_patch(ellip)

    proxy_ws_uc = mpatches.Ellipse(
        (0, 0), 1, 1, color=map_labels_to_colors["uspeed_uc"], alpha=0.3
    )
    proxy_ws = plt.Line2D(
        [0], [0], marker="o", linestyle="", color=map_labels_to_colors["uspeed"], markersize=6
    )

    ax3.scatter(zoom_df["wzon"], zoom_df["alt"], color=map_labels_to_colors["uspeed"], s=DOTS_SIZE)
    ax3.set_xlabel("Zonal Wind Speed (m/s)")
    ax3.set_ylabel("")
    ax3.set_yticklabels([])
    ax3.set_ylim(LOWERBOUND, UPPERBOUND)
    set_zoomed_xlim(ax3, zoom_df["wzon"].to_numpy(), zoom_df["wzon_uc"].to_numpy())
    ax3.grid(True)
    ax3.legend(
        [proxy_ws, proxy_ws_uc],
        ["Wind speed", "2σ Combined Unc."],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
    )

    plt.tight_layout()

    plt.subplots_adjust(
        top=0.775,
        bottom=0.10,
        left=0.10,
        right=0.95,
        hspace=0.20,
        wspace=0.25,
    )
    print(where, when)
    plt.show()