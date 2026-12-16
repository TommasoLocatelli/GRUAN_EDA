from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from statsmodels.graphics.tsaplots import plot_acf
from gruanpy.ssm.lll import UnivariateLLL
from gruanpy.ssm.llt import UnivariateLLT
from gruanpy.ssm.detllt import DeterministicLevelLLT

TEXT_SIZE = 16
plt.rcParams.update({
    "axes.titlesize": TEXT_SIZE,
    "axes.labelsize": TEXT_SIZE,
    "xtick.labelsize": TEXT_SIZE,
    "ytick.labelsize": TEXT_SIZE,
    "legend.fontsize": TEXT_SIZE,
    "figure.titlesize": TEXT_SIZE,
})

VAR_TO_UNITS = {
    "alt": "Altitude ($\\mathrm{m}$)",
    "temp": "Temperature ($\\mathrm{K}$)",
    "rh": "Relative Humidity ($\\%$)",
    "press": "Pressure ($\\mathrm{hPa}$)",
    "wvmr_mass": "Water Vapor Mixing Ratio ($\\mathrm{kg\\,kg^{-1}}$)",
    "wzon": "Zonal Wind Velocity ($\\mathrm{m\\,s^{-1}}$)",
    "wmeri": "Meridional Wind Velocity ($\\mathrm{m\\,s^{-1}}$)",
    "theta_v": "Virtual Potential Temperature ($\\mathrm{K}$)",
}


def add_text_page(pdf: PdfPages, text: str, title: str | None = None, fontsize: int = 8) -> None:
    """Append a plain monospace text page to a PdfPages report."""
    fig, ax = plt.subplots(figsize=(8.27, 11.69))  # A4 portrait
    ax.axis("off")

    y = 0.98
    if title:
        ax.text(
            0.01,
            y,
            title,
            fontsize=12,
            fontweight="bold",
            va="top",
            family="monospace",
        )
        y -= 0.04

    ax.text(
        0.01,
        y,
        text,
        fontsize=fontsize,
        va="top",
        family="monospace",
        wrap=True,
    )

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _instantiate_model(
    model_cls,
    endog,
    sigma2=None,
    model_kwargs=None,
    use_sigma2: bool = True,
):
    """Instantiate a gruanpy SSM model with or without a fixed measurement variance."""
    kwargs = dict(model_kwargs) if model_kwargs else {}
    if not use_sigma2 or sigma2 is None:
        return model_cls(endog, **kwargs)
    return model_cls(endog, sigma2, **kwargs)


def _resolve_zoom_slice(zoom, n_obs: int) -> tuple[int, int] | None:
    """Return validated (xmin, xmax) inclusive indices or None if zoom is disabled."""
    if isinstance(zoom, (tuple, list, np.ndarray)) and len(zoom) == 2 and n_obs > 0:
        xmin = max(0, int(zoom[0]))
        xmax = min(n_obs - 1, int(zoom[1]))
        if xmax >= xmin:
            return xmin, xmax
    return None


def _find_trend_index(results, ssm_class) -> int | None:
    """Return state index of the trend component if present, else None."""
    smoothed_state = np.asarray(results.smoothed_state, dtype=float)
    if smoothed_state.ndim < 2 or smoothed_state.shape[0] < 2:
        return None

    state_names = list(getattr(results.model, "state_names", None) or [])
    for idx, name in enumerate(state_names):
        lower = str(name).lower()
        if "trend" in lower or "slope" in lower:
            return idx

    cls_name = getattr(ssm_class, "__name__", "").lower()
    if "llt" in cls_name:
        return 1
    return None


def compute_finite_diff_trend(
    obs: np.ndarray,
    meas_sigma: np.ndarray,
    time_vals=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute first-difference trend (change per step / unit time) and propagated
    1-sigma uncertainty from observation 1-sigma uncertainties:
        d_obs[t] = (obs[t] - obs[t-1]) / dt[t]
        sigma_d[t] = sqrt(sigma[t]^2 + sigma[t-1]^2) / dt[t]
    """
    n = len(obs)
    fd_trend = np.full(n, np.nan, dtype=np.float64)
    fd_sigma = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return fd_trend, fd_sigma

    if time_vals is not None:
        t_arr = np.asarray(time_vals, dtype=np.float64).ravel()
        if np.issubdtype(np.asarray(time_vals).dtype, np.datetime64):
            dt = np.diff(t_arr) / 1e9
        else:
            dt = np.diff(t_arr)
        dt = np.where(np.isfinite(dt) & (dt > 0), dt, 1.0)
    else:
        dt = np.ones(n - 1, dtype=np.float64)

    diff_val = np.diff(obs) / dt
    diff_sd = np.sqrt(np.maximum(meas_sigma[1:] ** 2 + meas_sigma[:-1] ** 2, 0.0)) / dt

    fd_trend[1:] = diff_val
    fd_sigma[1:] = diff_sd
    return fd_trend, fd_sigma


def _find_bias_index(results) -> int | None:
    """Return state index of the bias component if present, else None."""
    bias_idx = getattr(results.model, "bias_index", None)
    smoothed_state = np.asarray(results.smoothed_state, dtype=float)
    if bias_idx is not None and 0 <= int(bias_idx) < smoothed_state.shape[0]:
        return int(bias_idx)

    state_names = list(getattr(results.model, "state_names", None) or [])
    for idx, name in enumerate(state_names):
        if "bias" in str(name).lower():
            return idx
    return None


def compute_loo_metrics(
    obs,
    sigma2,
    model,
    step: int = 1,
    fit_kwargs: dict | None = None,
    model_kwargs: dict | None = None,
    use_sigma2: bool = True,
    bias_scale: np.ndarray | None = None,
) -> dict:
    """
    Leave-one-out validation for a GRUANPY / statsmodels state-space model.
    Includes any scaled bias term (bias_scale * smoothed_bias_state) in predictions.
    """
    if fit_kwargs is None:
        fit_kwargs = {"maxiter": 200, "method": "powell", "disp": False}

    obs_arr = np.asarray(obs, dtype=np.float64).ravel()
    sigma2_arr = np.asarray(sigma2, dtype=np.float64)
    if sigma2_arr.ndim == 0:
        sigma2_arr = np.full_like(obs_arr, float(sigma2_arr), dtype=np.float64)
    else:
        sigma2_arr = sigma2_arr.ravel()

    scale_arr = None
    if bias_scale is not None:
        scale_arr = np.asarray(bias_scale, dtype=np.float64).ravel()
    elif model_kwargs and "bias_magnitude" in model_kwargs:
        scale_arr = np.asarray(model_kwargs["bias_magnitude"], dtype=np.float64).ravel()

    y_true = []
    y_pred = []
    y_sigma = []

    for i in range(0, len(obs_arr), step):
        if not np.isfinite(obs_arr[i]):
            continue

        train_obs = obs_arr.copy()
        train_sigma2 = sigma2_arr.copy()
        train_obs[i] = np.nan
        train_sigma2[i] = np.nan

        try:
            ssm = _instantiate_model(
                model,
                train_obs,
                train_sigma2,
                model_kwargs=model_kwargs,
                use_sigma2=use_sigma2,
            )
            res = ssm.fit(**fit_kwargs)
            sm_state = np.asarray(res.smoothed_state, dtype=np.float64)
            pred = float(sm_state[0, i])

            b_idx = _find_bias_index(res)
            if b_idx is not None and b_idx < sm_state.shape[0]:
                if scale_arr is not None and i < len(scale_arr):
                    pred += float(scale_arr[i] * sm_state[b_idx, i])
                elif getattr(res.model, "bias_magnitude", None) is not None:
                    m_arr = np.asarray(res.model.bias_magnitude, dtype=np.float64).ravel()
                    if i < len(m_arr):
                        pred += float(m_arr[i] * sm_state[b_idx, i])

            sd = float(np.sqrt(max(sigma2_arr[i], 0.0)))

            if np.isfinite(pred) and sd > 0 and np.isfinite(sd):
                y_true.append(float(obs_arr[i]))
                y_pred.append(pred)
                y_sigma.append(sd)
        except Exception as exc:
            print(f"LOO failed at index {i}: {exc}")

    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    sd_arr = np.asarray(y_sigma, dtype=np.float64)

    if true_arr.size == 0:
        nan_val = np.nan
        return {
            "rmse": nan_val,
            "mae": nan_val,
            "bias": nan_val,
            "reduced_chi2": nan_val,
            "z_mean": nan_val,
            "z_std": nan_val,
            "r": nan_val,
            "r2": nan_val,
            "n": 0,
            "obs": true_arr,
            "pred": pred_arr,
            "residuals": np.array([], dtype=np.float64),
            "z": np.array([], dtype=np.float64),
        }

    residuals = pred_arr - true_arr
    z = residuals / sd_arr

    rmse = float(np.sqrt(np.mean(residuals**2)))
    mae = float(np.mean(np.abs(residuals)))
    bias = float(np.mean(residuals))
    chi2_red = float(np.mean(z**2))
    r = float(np.corrcoef(true_arr, pred_arr)[0, 1]) if true_arr.size > 1 else np.nan
    r2 = float(r**2) if np.isfinite(r) else np.nan

    return {
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "reduced_chi2": chi2_red,
        "z_mean": float(np.mean(z)),
        "z_std": float(np.std(z)),
        "r": r,
        "r2": r2,
        "n": int(true_arr.size),
        "obs": true_arr,
        "pred": pred_arr,
        "residuals": residuals,
        "z": z,
    }


def report_smoothing_goodness(
    results,
    observations,
    ssm_class=UnivariateLLT,
    measurement_unc=None,
    path: str | Path = "test.pdf",
    plot: bool = True,
    zoom: bool | tuple[int, int] | list[int] = False,
    var: str = "alt",
    loo_step: int = 20,
    model_kwargs: dict | None = None,
    use_sigma2: bool | None = None,
    bias_scale: np.ndarray | None = None,
    time_vals=None,
) -> None:
    """Generate a diagnostic PDF report for a fitted state-space smoother."""
    obs = np.asarray(observations, dtype=np.float64).ravel()
    params_arr = np.asarray(results.params, dtype=np.float64).ravel()
    param_names = list(
        getattr(results.params, "index", None)
        or getattr(results.model, "param_names", None)
        or []
    )
    param_map = dict(zip(param_names, params_arr))

    prior_meas_unc_flag = True
    if "sigma2.measurement" in param_map:
        prior_meas_unc_flag = False
        measurement_sigma2 = np.full_like(
            obs, float(param_map["sigma2.measurement"]), dtype=np.float64
        )
        measurement_sigma = np.sqrt(np.maximum(measurement_sigma2, 0.0))
        measurement_unc_arr = 2.0 * measurement_sigma
    elif measurement_unc is not None:
        unc_raw = np.asarray(measurement_unc, dtype=np.float64)
        measurement_unc_arr = (
            np.full_like(obs, float(unc_raw), dtype=np.float64)
            if unc_raw.ndim == 0
            else unc_raw.ravel()
        )
        measurement_sigma = measurement_unc_arr / 2.0
        measurement_sigma2 = measurement_sigma**2
    else:
        measurement_unc_arr = np.full_like(obs, 1e-8, dtype=np.float64)
        measurement_sigma = measurement_unc_arr / 2.0
        measurement_sigma2 = measurement_sigma**2

    effective_use_sigma2 = prior_meas_unc_flag if use_sigma2 is None else bool(use_sigma2)

    smoothed_state = np.asarray(results.smoothed_state, dtype=np.float64)
    smoothed_state_cov = np.asarray(results.smoothed_state_cov, dtype=np.float64)

    smoother_state = smoothed_state[0]
    smoother_sigma2 = np.maximum(smoothed_state_cov[0, 0, :], 0.0)
    smoother_sigma = np.sqrt(smoother_sigma2)
    smoother_unc = 2.0 * smoother_sigma

    # Optional trend component
    trend_idx = _find_trend_index(results, ssm_class)
    has_trend = trend_idx is not None and trend_idx < smoothed_state.shape[0]
    if has_trend:
        trend_state = smoothed_state[trend_idx]
        trend_sigma2 = np.maximum(smoothed_state_cov[trend_idx, trend_idx, :], 0.0)
        trend_unc = 2.0 * np.sqrt(trend_sigma2)
        fd_trend, fd_sigma = compute_finite_diff_trend(obs, measurement_sigma, time_vals=time_vals)
        fd_unc = 2.0 * fd_sigma
    else:
        trend_state = trend_unc = fd_trend = fd_unc = None

    # Optional bias component
    bias_idx = _find_bias_index(results)
    has_bias = bias_idx is not None and bias_idx < smoothed_state.shape[0]
    bias_summary_lines = []
    if has_bias:
        bias_state = smoothed_state[bias_idx]
        bias_sigma2 = np.maximum(smoothed_state_cov[bias_idx, bias_idx, :], 0.0)
        bias_state_unc = 2.0 * np.sqrt(bias_sigma2)

        if bias_scale is not None:
            scale_arr = np.asarray(bias_scale, dtype=np.float64).ravel()
        elif model_kwargs and "bias_magnitude" in model_kwargs:
            scale_arr = np.asarray(model_kwargs["bias_magnitude"], dtype=np.float64).ravel()
        elif getattr(results.model, "bias_magnitude", None) is not None:
            scale_arr = np.asarray(results.model.bias_magnitude, dtype=np.float64).ravel()
        else:
            scale_arr = np.ones_like(bias_state, dtype=np.float64)

        scaled_bias = scale_arr * bias_state
        scaled_bias_unc = scale_arr * bias_state_unc
        fitted_state = smoother_state + scaled_bias

        mean_delta = float(np.nanmean(bias_state))
        mean_scaled_bias = float(np.nanmean(scaled_bias))
        max_abs_scaled_bias = float(np.nanmax(np.abs(scaled_bias)))
        mean_scaled_unc = float(np.nanmean(scaled_bias_unc))

        print(
            f"[Bias summary | var={var} | model={results.model.__class__.__name__}] "
            f"delta_hat={mean_delta:+.6g}, mean(bias_scale*delta)={mean_scaled_bias:+.6g}, "
            f"max|bias_scale*delta|={max_abs_scaled_bias:.6g}, mean(2*bias_scale*sigma_delta)={mean_scaled_unc:.6g}"
        )
        bias_summary_lines = [
            "Bias Component Summary",
            "----------------------",
            f"Mean smoothed bias state (delta) : {mean_delta:+.12f}",
            f"Mean scaled bias (scale*delta)   : {mean_scaled_bias:+.12f}",
            f"Max |scaled bias|                : {max_abs_scaled_bias:.12f}",
            f"Mean scaled 2-sigma uncertainty  : {mean_scaled_unc:.12f}",
        ]
    else:
        bias_state = bias_state_unc = scaled_bias = scaled_bias_unc = None
        fitted_state = smoother_state

    smoother_resid = obs - fitted_state
    valid_resid = smoother_resid[np.isfinite(smoother_resid)]

    ret = results.mle_retvals or {}
    sett = results.mle_settings or {}
    method = sett.get("optimizer", "unknown")
    converged = ret.get("converged", "unknown")
    iterations = ret.get("iterations", "unknown")
    fcalls = ret.get("fcalls", "unknown")
    warnflag = ret.get("warnflag", "unknown")
    fopt_val = ret.get("fopt", np.nan)
    fopt_str = (
        f"{float(fopt_val):.6f}"
        if fopt_val is not None and np.isfinite(float(fopt_val))
        else "nan"
    )

    aic = results.aic
    bic = results.bic
    hqic = results.hqic
    llf = results.llf

    rmse = float(np.sqrt(np.mean(valid_resid**2))) if valid_resid.size else np.nan
    mae = float(np.mean(np.abs(valid_resid))) if valid_resid.size else np.nan
    bias = float(np.mean(valid_resid)) if valid_resid.size else np.nan
    max_abs_resid = float(np.max(np.abs(valid_resid))) if valid_resid.size else np.nan

    valid_obs = obs[np.isfinite(obs) & np.isfinite(fitted_state)]
    valid_fit = fitted_state[np.isfinite(obs) & np.isfinite(fitted_state)]
    if valid_obs.size > 0:
        ss_res = float(np.sum((valid_obs - valid_fit) ** 2))
        ss_tot = float(np.sum((valid_obs - np.mean(valid_obs)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    else:
        r2 = np.nan

    dw = float(durbin_watson(valid_resid)) if valid_resid.size > 2 else np.nan
    lb = acorr_ljungbox(valid_resid, lags=[1, 5, 10], return_df=True)
    lb_p1 = float(lb.loc[1, "lb_pvalue"])
    lb_p5 = float(lb.loc[5, "lb_pvalue"])
    lb_p10 = float(lb.loc[10, "lb_pvalue"])

    loo_metrics = compute_loo_metrics(
        obs=obs,
        sigma2=measurement_sigma2,
        model=ssm_class,
        step=loo_step,
        fit_kwargs={"maxiter": 200, "method": "powell", "disp": False},
        model_kwargs=model_kwargs,
        use_sigma2=effective_use_sigma2,
        bias_scale=bias_scale,
    )

    summary_text = results.summary().as_text()
    summary_text += (
        "\n\nNote:\n"
        "- State Space Model Summary residuals in diagnostic tests are one-step-ahead "
        "prediction errors. Further analysis below evaluates smoothed-state residuals.\n"
    )
    summary_text += (
        "- Measurement uncertainty is fixed prior to MLE."
        if prior_meas_unc_flag
        else "- Measurement uncertainty is estimated via MLE."
    )

    mle_text = f"""
    Optimizer
    ---------
    Method               : {method}

    Convergence
    -----------
    Converged            : {converged}
    Iterations           : {iterations}
    Function evaluations : {fcalls}
    Warning flag         : {warnflag}

    Objective Function
    ------------------
    Final objective      : {fopt_str}

    Interpretation
    --------------
    Converged=True and Warning flag=0 indicate that the optimizer
    terminated successfully and a local optimum was found.
    """
    if bias_summary_lines:
        mle_text += "\n    " + "\n    ".join(bias_summary_lines) + "\n"

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ylabel = VAR_TO_UNITS.get(var, var)
    zoom_bounds = _resolve_zoom_slice(zoom, len(obs))

    with PdfPages(out_path) as pdf:
        add_text_page(pdf, str(summary_text), title="State Space Model Summary")
        add_text_page(pdf, mle_text, title="MLE Optimization")

        # 1. Observations vs Smoothed / Fitted State
        fig, ax = plt.subplots(figsize=(11, 6))
        x = np.arange(len(obs))

        ax.plot(x, obs, ".", color="black", alpha=0.5, label="Observations")
        if has_bias:
            ax.plot(x, smoother_state, color="tab:cyan", ls="--", lw=1.8, label="De-biased state ($\\hat{\\mu}$)")
            ax.plot(x, fitted_state, color="tab:blue", lw=2, label="Fitted obs ($\\hat{\\mu} + \\mathrm{bias}$)")
        else:
            ax.plot(x, smoother_state, color="tab:blue", lw=2, label="Smoothed state")

        if measurement_unc_arr is not None:
            ax.fill_between(
                x,
                obs - measurement_unc_arr,
                obs + measurement_unc_arr,
                color="gray",
                alpha=0.2,
                label="Observation uncertainty ($2\\sigma$)",
            )

        ax.fill_between(
            x,
            smoother_state - smoother_unc,
            smoother_state + smoother_unc,
            color="tab:blue",
            alpha=0.20,
            label="Smoothed state uncertainty ($2\\sigma$)",
        )

        if zoom_bounds is not None:
            xmin, xmax = zoom_bounds
            ax.set_xlim(xmin, xmax)
            yvals = np.concatenate([
                obs[xmin : xmax + 1],
                smoother_state[xmin : xmax + 1],
                fitted_state[xmin : xmax + 1],
            ])
            yvals = yvals[np.isfinite(yvals)]
            if yvals.size > 0:
                ymin, ymax = float(np.min(yvals)), float(np.max(yvals))
                pad = 0.05 * (ymax - ymin if ymax > ymin else 1.0)
                ax.set_ylim(ymin - pad, ymax + pad)
            ax.set_title("Observations vs Smoothed State (Zoom in)")
        else:
            ax.set_title("Observations vs Smoothed State")

        ax.set_xlabel("Time ($\\mathrm{s}$)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
        if plot:
            plt.show()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # 1b. Zoomed Trend Comparison (if trend state exists)
        if has_trend and zoom_bounds is not None:
            xmin, xmax = zoom_bounds
            xz = np.arange(xmin, xmax + 1)

            fig, ax = plt.subplots(figsize=(11, 6))
            ax.plot(xz, trend_state[xmin : xmax + 1], color="tab:blue", lw=2, label="Smoothed trend")
            ax.fill_between(
                xz,
                trend_state[xmin : xmax + 1] - trend_unc[xmin : xmax + 1],
                trend_state[xmin : xmax + 1] + trend_unc[xmin : xmax + 1],
                color="tab:blue",
                alpha=0.2,
                label="Smoothed trend unc ($2\\sigma$)",
            )

            ax.plot(xz, fd_trend[xmin : xmax + 1], "o--", color="tab:orange", lw=1.5, label="Finite-diff trend")
            ax.fill_between(
                xz,
                fd_trend[xmin : xmax + 1] - fd_unc[xmin : xmax + 1],
                fd_trend[xmin : xmax + 1] + fd_unc[xmin : xmax + 1],
                color="tab:orange",
                alpha=0.2,
                label="Finite-diff unc ($2\\sigma$, propagated)",
            )

            y_trend_vals = np.concatenate([
                trend_state[xmin : xmax + 1] - trend_unc[xmin : xmax + 1],
                trend_state[xmin : xmax + 1] + trend_unc[xmin : xmax + 1],
                fd_trend[xmin : xmax + 1] - fd_unc[xmin : xmax + 1],
                fd_trend[xmin : xmax + 1] + fd_unc[xmin : xmax + 1],
            ])
            y_trend_vals = y_trend_vals[np.isfinite(y_trend_vals)]
            if y_trend_vals.size > 0:
                ymin, ymax = float(np.min(y_trend_vals)), float(np.max(y_trend_vals))
                pad = 0.05 * (ymax - ymin if ymax > ymin else 1.0)
                ax.set_ylim(ymin - pad, ymax + pad)

            ax.set_xlim(xmin, xmax)
            ax.set_title("Trend Comparison: Smoothed vs Finite Difference (Zoom in)")
            ax.set_xlabel("Time index")
            ax.set_ylabel("Trend")
            ax.grid(True, alpha=0.3)
            ax.legend()
            if plot:
                plt.show()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        # 1c. Zoomed Scaled Bias Comparison (if bias state exists)
        if has_bias and zoom_bounds is not None:
            xmin, xmax = zoom_bounds
            xz = np.arange(xmin, xmax + 1)

            zoom_bias_vals = bias_state[xmin : xmax + 1]
            zoom_bias_vals = zoom_bias_vals[np.isfinite(zoom_bias_vals)]
            est_bias_val = (
                float(np.mean(zoom_bias_vals))
                if zoom_bias_vals.size > 0
                else float(np.nanmean(bias_state))
            )

            uc_zoom_vals = measurement_unc_arr[xmin : xmax + 1]
            uc_zoom_vals = uc_zoom_vals[np.isfinite(uc_zoom_vals)]
            if uc_zoom_vals.size > 0:
                uc_min = float(np.min(uc_zoom_vals))
                uc_max = float(np.max(uc_zoom_vals))
            else:
                uc_all = measurement_unc_arr[np.isfinite(measurement_unc_arr)]
                uc_min = float(np.min(uc_all)) if uc_all.size > 0 else np.nan
                uc_max = float(np.max(uc_all)) if uc_all.size > 0 else np.nan

            fig, ax = plt.subplots(figsize=(11, 6))
            ax.plot(
                xz,
                scaled_bias[xmin : xmax + 1],
                color="tab:green",
                lw=2,
                label=f"Scaled bias ($\\hat{{\\delta}}={est_bias_val:+.4g}$)",
            )
            ax.fill_between(
                xz,
                scaled_bias[xmin : xmax + 1] - scaled_bias_unc[xmin : xmax + 1],
                scaled_bias[xmin : xmax + 1] + scaled_bias_unc[xmin : xmax + 1],
                color="tab:green",
                alpha=0.2,
                label=f"Scaled bias unc ($2\\sigma$; uc_ucor(2$\\sigma$) [{uc_min:.4g}, {uc_max:.4g}])",
            )
            ax.axhline(0.0, color="black", ls="--", lw=1)

            y_bias_vals = np.concatenate([
                scaled_bias[xmin : xmax + 1] - scaled_bias_unc[xmin : xmax + 1],
                scaled_bias[xmin : xmax + 1] + scaled_bias_unc[xmin : xmax + 1],
            ])
            y_bias_vals = y_bias_vals[np.isfinite(y_bias_vals)]
            if y_bias_vals.size > 0:
                ymin, ymax = float(np.min(y_bias_vals)), float(np.max(y_bias_vals))
                pad = 0.05 * (ymax - ymin if ymax > ymin else 1.0)
                ax.set_ylim(ymin - pad, ymax + pad)

            ax.set_xlim(xmin, xmax)
            ax.set_title("Scaled Bias Component (Zoom in)")
            ax.set_xlabel("Time index")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            ax.legend()
            if plot:
                plt.show()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        # 2. Smoother Residuals
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(x, smoother_resid, color="tab:blue", label="Residuals")
        ax.axhline(0, color="black", ls="--")
        if np.isfinite(rmse):
            ax.axhline(rmse, color="red", ls=":", label="$\\pm$RMSE")
            ax.axhline(-rmse, color="red", ls=":")
        ax.set_title("Smoother Residuals")
        ax.set_xlabel("Time ($\\mathrm{s}$)")
        ax.set_ylabel("Residual")
        ax.grid(True, alpha=0.3)
        ax.legend()
        if plot:
            plt.show()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # 3. Residual ACF
        fig, ax = plt.subplots(figsize=(11, 5))
        max_lags = min(50, max(1, len(valid_resid) // 4))
        plot_acf(valid_resid, lags=max_lags, ax=ax, zero=False)
        ax.set_title("Residual Autocorrelation Function (ACF)")
        ax.set_xlabel("Lag")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if plot:
            plt.show()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fit_text = f"""

        Residual Metrics
        ----------------

        RMSE                : {rmse:.12f}

            Lower is better.
            Represents the typical reconstruction error.

        MAE                 : {mae:.12f}

            Lower is better.
            Average absolute residual.

        Bias                : {bias:.12f}

            Expected value close to zero.
            Indicates systematic over/under estimation.

        Maximum |Residual|  : {max_abs_resid:.12f}

        R²                  : {r2:.12f}

            Fraction of variance reproduced by the smoothed state.


        Information Criteria
        --------------------

        Log-Likelihood      : {llf:.3f}

        AIC                 : {aic:.3f}

        BIC                 : {bic:.3f}

        HQIC                : {hqic:.3f}


        Residual Dependence Diagnostics
        -------------------------------

        Durbin-Watson       : {dw:.12f}

            Target ≈ 2

            DW < 2 :
                positive autocorrelation

            DW > 2 :
                negative autocorrelation


        Ljung-Box p-values

        Lag 1              : {lb_p1:.12f}

        Lag 5              : {lb_p5:.12f}

        Lag 10             : {lb_p10:.12f}

        Target:
            p > 0.05

        Interpretation:

            p > 0.05
                no significant residual autocorrelation detected

            p ≤ 0.05
                remaining temporal structure exists
                and may not be explained by the model


        Notes
        -----

        These diagnostics are computed on
        observation minus smoothed-state residuals.

        They evaluate the reconstruction quality
        and residual temporal structure.

        They are not one-step-ahead forecast errors
        and should not be interpreted as formal
        state-space innovation diagnostics.
        """
        add_text_page(pdf, fit_text, title="Goodness of Fit")

        loo_text = f"""

        Leave-One-Out Cross Validation
        ------------------------------

        Sample Size
        -----------

        Number of validation cases : {loo_metrics["n"]}


        Prediction Error Metrics
        ------------------------

        RMSE                       : {loo_metrics["rmse"]:.12f}

            Lower is better.

            Root Mean Square Error of the leave-one-out
            reconstruction. Measures typical prediction
            error when one observation is withheld.


        MAE                        : {loo_metrics["mae"]:.12f}

            Lower is better.

            Mean Absolute Error of the leave-one-out
            prediction.


        Bias                       : {loo_metrics["bias"]:.12f}

            Target ≈ 0.

            Positive values indicate systematic
            overestimation.

            Negative values indicate systematic
            underestimation.


        Prediction Skill
        ----------------

        R²                         : {loo_metrics["r2"]:.12f}

            Fraction of variance reproduced when
            individual observations are withheld.

            Values close to 1 indicate that the model
            successfully reconstructs missing observations.


        Uncertainty Consistency
        -----------------------

        Reduced χ²                : {loo_metrics["reduced_chi2"]:.12f}

            Target ≈ 1.

            χ² < 1:
                Prediction errors are smaller than
                expected from the stated observation
                uncertainties.

                This may indicate conservative
                uncertainty estimates or a highly
                predictive model.

            χ² > 1:
                Prediction errors are larger than
                expected from the observation
                uncertainties.

                This may indicate underestimated
                uncertainties or model deficiencies.


        Standardized Residual Mean : {loo_metrics["z_mean"]:.12f}

            Target ≈ 0.

            Measures systematic bias relative to the
            observation uncertainty.


        Standardized Residual Std  : {loo_metrics["z_std"]:.12f}

            Target ≈ 1.

            Std < 1:
                Prediction errors are smaller than
                expected from the uncertainty model.

            Std > 1:
                Prediction errors are larger than
                expected from the uncertainty model.


        Interpretation
        --------------

        Leave-One-Out validation evaluates the ability
        of the state-space model to reconstruct an
        observation that was not used during fitting.

        For each observation:

1. The observation is removed.
2. The model is refitted.
3. The removed value is reconstructed from
            neighbouring observations.
4. The prediction is compared with the
            true withheld observation.

        This procedure provides a direct measure of
        interpolation performance and tests whether the
        estimated uncertainty is statistically
        consistent with the observed reconstruction
        errors.

        Recommended targets:

            RMSE               -> as small as possible
            MAE                -> as small as possible
            Bias               -> approximately zero
            R²                 -> close to one
            Reduced χ²         -> close to one
            z mean             -> approximately zero
            z std              -> approximately one
            """
        add_text_page(pdf, loo_text, title="Leave-One-Out Validation")

    print(f"Saved report: {out_path}")