from __future__ import annotations

from pathlib import Path
from typing import Any

import gruanpy as gp
from gruanpy.physics.pblh import apply_pblh_methods
from gruanpy.plots.color_map import map_labels_to_colors
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FIT_ROOT = Path(r"apps\pblh_unc_v1\outputs\3.2_ten_test")
PREPROC_PATHS: dict[str, Path] = {
    "HKO": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_HKO_preprocessed.pkl"),
    "LAU": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LAU_preprocessed.pkl"),
    "LIN": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LIN_preprocessed.pkl"),
}

SITE = "HKO"
PIDS: list[str] | None = None  # None -> iterates through all PIDs in smoothed_states.parquet
OPTIMIZER = "powell"  # e.g. "powell", "lbfgs", "nm"
MODEL_FAMILY = "LLT"  # e.g. "LLL", "LLT", "DetLLT"
VARIANT = "fixed_uc"  # e.g. "mle", "fixed_uc", "fixed_uc_ucor", "fixed_uc_ucor_bias_uc_cor"
VARIABLES = ["alt", "theta_v", "rh", "wzon", "wmeri"]
PBLH_METHODS = ["pblh_pm", "pblh_theta", "pblh_rh", "pblh_Ri"]
PBLH_KEYS = ["pm", "theta", "rh", "ri"]
SHOW_PLOTS = True

VAR_LABELS = {
    "theta_v": r"$\theta_v$ [K]",
    "rh": r"RH [%]",
    "wzon": r"$u$ [m/s]",
    "wmeri": r"$v$ [m/s]",
}

VIOLIN_ORDER = ["PM", "THETA", "RH", "RI"]
VIOLIN_TICK_LABELS = ["PM", r"$\theta_v$", "RH", "Ri"]


def _extract_pblh_dict(df_in: pd.DataFrame) -> dict[str, float]:
    work = df_in.copy()
    vals = apply_pblh_methods(work, methods=PBLH_METHODS, values=True)
    return {
        key: (float(val) if val is not None and np.isfinite(val) else np.nan)
        for key, val in zip(PBLH_KEYS, vals)
    }


def _load_sim_draws(
    sim_dir: Path, pid: str, var: str, fam: str, variant: str, opt: str
) -> np.ndarray | None:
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
    out = base_df.copy()
    for var, vals in var_series.items():
        if len(vals) == len(out):
            out[var] = vals
    return out


def _span_with_unc(values: np.ndarray, unc: np.ndarray) -> tuple[float, float]:
    lo = float(np.nanmin(values - unc))
    hi = float(np.nanmax(values + unc))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        lo = float(np.nanmin(values))
        hi = float(np.nanmax(values))
    return lo, hi


def _plot_violin_profile(
    pid: str,
    obs_df: pd.DataFrame,
    smooth_df: pd.DataFrame,
    smooth_unc: dict[str, np.ndarray],
    pblh_info: dict[str, dict[str, Any]],
) -> None:
    alt_o = pd.to_numeric(obs_df["alt"], errors="coerce").to_numpy(dtype=float)
    alt_s = pd.to_numeric(smooth_df["alt"], errors="coerce").to_numpy(dtype=float)

    thv_o = pd.to_numeric(obs_df["theta_v"], errors="coerce").to_numpy(dtype=float)
    thv_s = pd.to_numeric(smooth_df["theta_v"], errors="coerce").to_numpy(dtype=float)
    thv_o_unc = pd.to_numeric(obs_df.get("theta_v_uc", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    thv_s_unc = smooth_unc.get("theta_v", np.zeros_like(thv_s))

    rh_o = pd.to_numeric(obs_df["rh"], errors="coerce").to_numpy(dtype=float)
    rh_s = pd.to_numeric(smooth_df["rh"], errors="coerce").to_numpy(dtype=float)
    rh_o_unc = pd.to_numeric(obs_df.get("rh_uc", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    rh_s_unc = smooth_unc.get("rh", np.zeros_like(rh_s))

    wind_col = "wmeri" if obs_df["wmeri"].notna().any() else "wzon"
    w_o = pd.to_numeric(obs_df[wind_col], errors="coerce").to_numpy(dtype=float)
    w_s = pd.to_numeric(smooth_df[wind_col], errors="coerce").to_numpy(dtype=float)
    w_o_unc = pd.to_numeric(obs_df.get(f"{wind_col}_uc", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    w_s_unc = smooth_unc.get(wind_col, np.zeros_like(w_s))

    fig, axes = plt.subplots(1, 4, figsize=(24, 6.2))
    ymin = -50.0
    ymax = float(np.nanmax([np.nanmax(alt_o), np.nanmax(alt_s)]) + 50.0)

    # 1. theta_v (obs & smoothed values + 2sigma uncertainties)
    ax = axes[0]
    thv_xmin, thv_xmax = _span_with_unc(
        np.concatenate([thv_o, thv_s]),
        np.concatenate([thv_o_unc, thv_s_unc]),
    )
    ax.plot(thv_o, alt_o, color=map_labels_to_colors["theta"], alpha=0.75, label=r"Obs. $\theta_v$")
    ax.fill_betweenx(
        alt_o,
        thv_o - thv_o_unc,
        thv_o + thv_o_unc,
        color=map_labels_to_colors["theta_uc"],
        alpha=0.3,
        label=r"Obs. $\theta_v$ $2\sigma$",
    )
    ax.plot(thv_s, alt_s, color=map_labels_to_colors["temp"], lw=2, alpha=0.85, label=r"Smoothed $\theta_v$")
    ax.fill_betweenx(
        alt_s,
        thv_s - thv_s_unc,
        thv_s + thv_s_unc,
        color=map_labels_to_colors["temp_uc"],
        alpha=0.3,
        label=r"Smoothed $\theta_v$ $2\sigma$",
    )
    for key, col, ucol, ls in [
        ("pm", "pblh_pm", "pblh_pm_uc", "--"),
        ("theta", "pblh_theta", "pblh_theta_uc", "-."),
    ]:
        info = pblh_info.get(key)
        if info and np.isfinite(info["value"]):
            ax.axhline(info["value"], color=map_labels_to_colors[col], ls=ls, lw=1.4)
        if info and np.isfinite(info["median"]):
            ax.axhline(info["median"], color=map_labels_to_colors[col], ls="-", lw=1.6)
            ax.fill_between([thv_xmin, thv_xmax], info["low"], info["high"], color=map_labels_to_colors[ucol], alpha=0.22)
    ax.set_xlim(thv_xmin, thv_xmax)
    ax.set_xlabel(VAR_LABELS["theta_v"])
    ax.set_ylabel("Altitude [m]")
    ax.set_ylim(ymin, ymax)
    ax.grid(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=12)

    # 2. RH (obs & smoothed values + 2sigma uncertainties)
    ax = axes[1]
    rh_xmin, rh_xmax = _span_with_unc(
        np.concatenate([rh_o, rh_s]),
        np.concatenate([rh_o_unc, rh_s_unc]),
    )
    ax.plot(rh_o, alt_o, color=map_labels_to_colors["rh"], alpha=0.75, label="Obs. RH")
    ax.fill_betweenx(
        alt_o,
        rh_o - rh_o_unc,
        rh_o + rh_o_unc,
        color=map_labels_to_colors["rh_uc"],
        alpha=0.3,
        label=r"Obs. RH $2\sigma$",
    )
    ax.plot(rh_s, alt_s, color=map_labels_to_colors["press"], lw=2, alpha=0.85, label="Smoothed RH")
    ax.fill_betweenx(
        alt_s,
        rh_s - rh_s_unc,
        rh_s + rh_s_unc,
        color=map_labels_to_colors["press_uc"],
        alpha=0.3,
        label=r"Smoothed RH $2\sigma$",
    )
    info = pblh_info.get("rh")
    if info and np.isfinite(info["value"]):
        ax.axhline(info["value"], color=map_labels_to_colors["pblh_rh"], ls="--", lw=1.4)
    if info and np.isfinite(info["median"]):
        ax.axhline(info["median"], color=map_labels_to_colors["pblh_rh"], ls="-", lw=1.6)
        ax.fill_between([rh_xmin, rh_xmax], info["low"], info["high"], color=map_labels_to_colors["pblh_rh_uc"], alpha=0.22)
    ax.set_xlim(rh_xmin, rh_xmax)
    ax.set_xlabel(VAR_LABELS["rh"])
    ax.set_ylim(ymin, ymax)
    ax.set_yticklabels([])
    ax.grid(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=12)

    # 3. Wind (obs & smoothed values + 2sigma uncertainties)
    ax = axes[2]
    w_xmin, w_xmax = _span_with_unc(
        np.concatenate([w_o, w_s]),
        np.concatenate([w_o_unc, w_s_unc]),
    )
    wind_label = VAR_LABELS.get(wind_col, wind_col)
    ax.plot(w_o, alt_o, color=map_labels_to_colors["uspeed"], alpha=0.75, label=f"Obs. {wind_label}")
    ax.fill_betweenx(
        alt_o,
        w_o - w_o_unc,
        w_o + w_o_unc,
        color=map_labels_to_colors["uspeed_uc"],
        alpha=0.3,
        label=rf"Obs. {wind_label} $2\sigma$",
    )
    ax.plot(w_s, alt_s, color=map_labels_to_colors["es"], lw=2, alpha=0.85, label=f"Smoothed {wind_label}")
    ax.fill_betweenx(
        alt_s,
        w_s - w_s_unc,
        w_s + w_s_unc,
        color=map_labels_to_colors["es_uc"],
        alpha=0.3,
        label=rf"Smoothed {wind_label} $2\sigma$",
    )
    info = pblh_info.get("ri")
    if info and np.isfinite(info["value"]):
        ax.axhline(info["value"], color=map_labels_to_colors["pblh_Ri"], ls="--", lw=1.4)
    if info and np.isfinite(info["median"]):
        ax.axhline(info["median"], color=map_labels_to_colors["pblh_Ri"], ls="-", lw=1.6)
        ax.fill_between([w_xmin, w_xmax], info["low"], info["high"], color=map_labels_to_colors["pblh_Ri_uc"], alpha=0.22)
    ax.set_xlim(w_xmin, w_xmax)
    ax.set_xlabel(wind_label)
    ax.set_ylim(ymin, ymax)
    ax.set_yticklabels([])
    ax.grid(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=12)

    # 4. Violin panel (PBLH estimates & uncertainties in legend)
    ax = axes[3]
    frames = []
    for key in PBLH_KEYS:
        samples = pblh_info.get(key, {}).get("samples")
        if samples is not None:
            s = pd.to_numeric(pd.Series(samples), errors="coerce").dropna()
            if not s.empty:
                frames.append(pd.DataFrame({"PBLH": s.to_numpy(), "Method": key.upper()}))
    if frames:
        df_violin = pd.concat(frames, ignore_index=True)
        sns.violinplot(
            data=df_violin,
            x="Method",
            y="PBLH",
            order=VIOLIN_ORDER,
            ax=ax,
            palette={
                "PM": map_labels_to_colors["pblh_pm"],
                "THETA": map_labels_to_colors["pblh_theta"],
                "RH": map_labels_to_colors["pblh_rh"],
                "RI": map_labels_to_colors["pblh_Ri"],
            },
            cut=0,
            inner="quartile",
            linewidth=1.2,
        )
    ax.set_xticks(range(len(VIOLIN_ORDER)))
    ax.set_xticklabels(VIOLIN_TICK_LABELS)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("")
    ax.set_yticklabels([])
    ax.grid(True)

    pblh_handles = []
    for key, label, col in [
        ("pm", "PM", "pblh_pm"),
        ("theta", r"$\theta_v$", "pblh_theta"),
        ("rh", "RH", "pblh_rh"),
        ("ri", "Ri", "pblh_Ri"),
    ]:
        info = pblh_info.get(key)
        if not info:
            continue
        obs_str = f"{info['value']:.0f}" if np.isfinite(info["value"]) else "nan"
        med_str = f"{info['median']:.0f}" if np.isfinite(info["median"]) else "nan"
        lo_str = f"{info['low']:.0f}" if np.isfinite(info["low"]) else "nan"
        hi_str = f"{info['high']:.0f}" if np.isfinite(info["high"]) else "nan"
        pblh_handles.append(
            Patch(
                facecolor=map_labels_to_colors[col],
                alpha=0.65,
                edgecolor=map_labels_to_colors[col],
                label=f"{label}: Obs={obs_str} m, MC = [{lo_str}, {med_str}, {hi_str}] m",
            )
        )
    if pblh_handles:
        ax.legend(handles=pblh_handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=11)

    fig.suptitle(f"{SITE} PID {pid} — {MODEL_FAMILY}/{VARIANT}/{OPTIMIZER}", y=0.98)
    plt.tight_layout()
    plt.subplots_adjust(top=0.68, bottom=0.12, left=0.06, right=0.99, wspace=0.18)
    plt.show()
    plt.close(fig)


def run_pid(
    pid: str,
    sub_pid: pd.DataFrame,
    dataset: dict[str, Any],
    sim_dir: Path,
    optimizer: str = OPTIMIZER,
    model_family: str = MODEL_FAMILY,
    variant: str = VARIANT,
) -> dict[str, Any]:
    if pid not in dataset:
        raise KeyError(f"PID {pid} not found in {PREPROC_PATHS[SITE]}")
    base_data = dataset[pid].data.copy()

    # 1. Observations
    obs_pblh = _extract_pblh_dict(base_data)

    # 2. Smoothed states
    smooth_series: dict[str, np.ndarray] = {}
    smooth_unc: dict[str, np.ndarray] = {}
    for var in VARIABLES:
        v_df = sub_pid[sub_pid["var"] == var].sort_values("step")
        if not v_df.empty and len(v_df) == len(base_data):
            col = "fitted_mean" if "fitted_mean" in v_df.columns else "level_mean"
            smooth_series[var] = v_df[col].to_numpy(dtype=float)
            if "level_var" in v_df.columns:
                smooth_unc[var] = np.sqrt(
                    np.maximum(pd.to_numeric(v_df["level_var"], errors="coerce").to_numpy(dtype=float), 0.0)
                )
    smooth_df = _build_profile_df(base_data, smooth_series)
    smooth_pblh = _extract_pblh_dict(smooth_df)

    # 3. Simulations
    sim_by_var: dict[str, np.ndarray] = {}
    for var in VARIABLES:
        draws = _load_sim_draws(sim_dir, pid, var, model_family, variant, optimizer)
        if draws is not None and draws.shape[1] == len(base_data):
            sim_by_var[var] = draws

    n_sim = min((arr.shape[0] for arr in sim_by_var.values()), default=0)
    sim_records: list[dict[str, float]] = []
    for i in range(n_sim):
        draw_df = _build_profile_df(base_data, {var: arr[i] for var, arr in sim_by_var.items()})
        sim_records.append(_extract_pblh_dict(draw_df))
    sim_pblh_df = pd.DataFrame(sim_records)

    summary = pd.DataFrame({
        "obs": pd.Series(obs_pblh),
        "smoothed": pd.Series(smooth_pblh),
        "sim_mean": sim_pblh_df.mean() if not sim_pblh_df.empty else np.nan,
        "sim_median": sim_pblh_df.median() if not sim_pblh_df.empty else np.nan,
        "sim_q025": sim_pblh_df.quantile(0.025) if not sim_pblh_df.empty else np.nan,
        "sim_q975": sim_pblh_df.quantile(0.975) if not sim_pblh_df.empty else np.nan,
    })
    print(f"\n[{SITE} | PID {pid}] PBLH summary ({model_family}/{variant}/{optimizer}):")
    print(summary.round(2))

    pblh_info: dict[str, dict[str, Any]] = {}
    for key in PBLH_KEYS:
        samples = sim_pblh_df[key].to_numpy(dtype=float) if key in sim_pblh_df.columns else np.array([])
        pblh_info[key] = {
            "value": obs_pblh.get(key, np.nan),
            "smoothed": smooth_pblh.get(key, np.nan),
            "median": float(np.nanmedian(samples)) if samples.size else np.nan,
            "low": float(np.nanpercentile(samples, 2.5)) if samples.size else np.nan,
            "high": float(np.nanpercentile(samples, 97.5)) if samples.size else np.nan,
            "samples": samples,
        }

    if SHOW_PLOTS:
        _plot_violin_profile(pid, base_data, smooth_df, smooth_unc, pblh_info)

    return {"pid": pid, "summary": summary, "pblh_info": pblh_info}


def run_loop(
    site: str = SITE,
    pids: list[str] | None = PIDS,
    optimizer: str = OPTIMIZER,
    model_family: str = MODEL_FAMILY,
    variant: str = VARIANT,
) -> list[dict[str, Any]]:
    site_out = FIT_ROOT / site
    states_df = pd.read_parquet(site_out / "smoothed_states.parquet")
    states_df["pid"] = states_df["pid"].astype(str)

    sub = states_df[
        (states_df["optimizer"] == optimizer)
        & (states_df["model_family"] == model_family)
        & (states_df["variant"] == variant)
    ]
    if sub.empty:
        raise ValueError(f"No smoothed states for {site} {model_family}/{variant}/{optimizer}")

    ordered_pids = (
        [str(p) for p in pids]
        if pids is not None
        else list(dict.fromkeys(sub["pid"].astype(str)))
    )

    dataset = gp.read_pkl(PREPROC_PATHS[site])
    sim_dir = site_out / "sim_states"
    results: list[dict[str, Any]] = []

    for pid in ordered_pids:
        sub_pid = sub[sub["pid"] == pid]
        if sub_pid.empty:
            print(f"[skip] PID {pid} not found in filtered smoothed states.")
            continue
        try:
            results.append(
                run_pid(
                    pid=pid,
                    sub_pid=sub_pid,
                    dataset=dataset,
                    sim_dir=sim_dir,
                    optimizer=optimizer,
                    model_family=model_family,
                    variant=variant,
                )
            )
        except KeyboardInterrupt:
            print(f"\nStopped by user after PID {pid}.")
            plt.close("all")
            break

    return results


if __name__ == "__main__":
    run_loop()