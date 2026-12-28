"""Example code to compute PBLH using different methods and plot GRUAN RS41 GDP profiles."""

from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt

import gruanpy as gp
from gruanpy.physics.pblh import apply_pblh_methods
from gruanpy.plots.color_map import map_labels_to_colors

folder = os.path.join("data", "products_RS41-GDP-1_POT_2025")
file_paths = sorted(
    os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".nc")
)

methods = ["pblh_pm", "pblh_theta", "pblh_rh", "pblh_q", "pblh_Ri"]
linestyles = ["--", "-.", ":", (0, (5, 10))]

for file_path in file_paths[:5]:
    gdp = gp.read_gdp(file_path, upper_bound=True)
    where = gdp.get_global_attr("g.Site.Name", "unknown")
    when = gdp.get_global_attr("g.Measurement.StartTime", "unknown")

    data = apply_pblh_methods(gdp.data, methods=methods, inplace=False)
    wspeed = np.hypot(data["uspeed"], data["vspeed"]) if {"uspeed", "vspeed"}.issubset(data) else None

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle(f"GRUAN Profile: {where}, {when}", fontsize=16)

    panels = [
        (axes[0, 0], "temp", "Temperature (K)", "Temperature vs Altitude"),
        (axes[0, 1], "virtual_temp", "Virtual Temperature (K)", "Virtual Temperature vs Altitude"),
        (axes[0, 2], "virtual_theta", "Virtual Potential Temperature (K)", "Virtual Potential Temperature vs Altitude"),
        (axes[1, 0], "rh", "Relative Humidity (%)", "RH vs Altitude"),
        (axes[1, 1], None, "Wind Speed (m/s)", "Wind Speed vs Altitude"),
        (axes[1, 2], "Ri_b", "Richardson Number", "Richardson Number vs Altitude"),
    ]

    for ax, col, xlabel, title in panels:
        if col == "temp":
            ax.plot(data["temp"], data["alt"], color=map_labels_to_colors["temp"])
        elif col == "virtual_temp":
            ax.plot(data["virtual_temp"], data["alt"], color=map_labels_to_colors["virtual_temp"])
        elif col == "virtual_theta":
            ax.plot(data["virtual_theta"], data["alt"], color=map_labels_to_colors["theta"])
        elif col == "rh":
            ax.plot(data["rh"], data["alt"], color=map_labels_to_colors["rh"])
        elif col is None and wspeed is not None:
            ax.plot(wspeed, data["alt"], color=map_labels_to_colors["wspeed"])
        elif col == "Ri_b":
            ax.plot(data["Ri_b"], data["alt"], color=map_labels_to_colors["Ri_b"])

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Altitude (m)")
        ax.set_title(title)
        ax.grid(True)

        for idx, label in enumerate(methods):
            if label in data.columns and (data[label] == 1).any():
                pblh = data.loc[data[label] == 1, "alt"].iloc[0]
                ax.axhline(
                    y=pblh,
                    color=map_labels_to_colors[label],
                    linestyle=linestyles[idx % len(linestyles)],
                    linewidth=2,
                    label=label,
                    alpha=0.7,
                )

    axes[0, 0].legend(loc="best")
    fig.tight_layout()
    plt.show()