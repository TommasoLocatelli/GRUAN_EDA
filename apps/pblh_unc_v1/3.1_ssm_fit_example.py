from pathlib import Path
import gruanpy as gp
import numpy as np
from tqdm import tqdm

from gruanpy.ssm.lll import UnivariateLLL
from gruanpy.ssm.llt import UnivariateLLT
from gruanpy.ssm.detllt import DeterministicLevelLLT
from gruanpy.ssm.meas_unc import FixedMeasLLL, FixedMeasLLT, FixedMeasDetLLT
from gruanpy.ssm.meas_bias import (
    FixedMeasBiasLLL,
    FixedMeasBiasLLT,
    FixedMeasBiasDetLLT,
)
from apps.pblh_unc_v1.ssm_fit_report_utils import VAR_TO_UNITS, report_smoothing_goodness

PATHS = {
    "HKO": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_HKO_preprocessed.pkl"),
    "LAU": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LAU_preprocessed.pkl"),
    "LIN": Path(r"apps\pblh_unc_v1\pkls\gdp_2024_LIN_preprocessed.pkl"),
}

REPORT_ROOT = Path(r"apps\pblh_unc_v1\reports\3.1_ssm_fit")

# (base_mle_cls, fixed_uc_cls, fixed_uc_bias_cls)
MODEL_FAMILIES = [
    (UnivariateLLL, FixedMeasLLL, FixedMeasBiasLLL),
    (UnivariateLLT, FixedMeasLLT, FixedMeasBiasLLT),
    (DeterministicLevelLLT, FixedMeasDetLLT, FixedMeasBiasDetLLT),
]

ZOOM=(60, 200)
def _build_report_path(
    root: Path,
    pid: str,
    var: str,
    model_name: str,
    opt: str,
    tag: str,
) -> Path:
    return root / var / f"3.1_ssm_fit_{pid}_{var}_{model_name}_{opt}_{tag}.pdf"


if __name__ == "__main__":
    dataset = gp.read_pkl(PATHS["HKO"])

    opts = ["powell"]
    vars_to_fit = ["alt", "wzon", "rh", "wmeri", "theta_v"]
    gruan_unc_coefs = [1.0]  # e.g., [0.1, 1.0, 10.0]

    for pid, gdp in list(dataset.items())[1:2]:
        data = gdp.data
        time_vals = data["time"] if "time" in data.columns else None

        for var in tqdm(vars_to_fit, desc=f"PID {pid}"):
            if var not in VAR_TO_UNITS:
                raise KeyError(f"Variable '{var}' missing from VAR_TO_UNITS")

            obs = data[var].to_numpy(dtype=float)

            # Expanded (2-sigma) uncertainties -> 1-sigma equivalents
            uc_2sigma = data[f"{var}_uc"].to_numpy(dtype=float)
            ucor_2sigma = (
                data[f"{var}_uc_ucor"].to_numpy(dtype=float)
                if f"{var}_uc_ucor" in data.columns
                else uc_2sigma.copy()
            )
            uc_equals_ucor = bool(np.allclose(uc_2sigma, ucor_2sigma, equal_nan=True))

            cor_2sigma = (
                data[f"{var}_uc_cor"].to_numpy(dtype=float)
                if f"{var}_uc_cor" in data.columns
                else np.zeros_like(obs, dtype=float)
            )
            bias_magnitude = 0.5 * cor_2sigma
            has_nonzero_bias = bool(np.any(np.isfinite(bias_magnitude) & (bias_magnitude > 0)))

            for opt in opts:
                for base_cls, fixed_cls, bias_cls in MODEL_FAMILIES:
                    # 1. No prior info on measurement uncertainty (MLE)
                    ssm_mle = base_cls(obs)
                    results_mle = ssm_mle.fit(maxiter=500, method=opt, disp=True)
                    mle_model_name = ssm_mle.__class__.__name__

                    report_smoothing_goodness(
                        results=results_mle,
                        observations=obs,
                        ssm_class=base_cls,
                        measurement_unc=uc_2sigma,
                        path=_build_report_path(
                            REPORT_ROOT, pid, var, mle_model_name, opt, "mle"
                        ),
                        plot=False,
                        zoom=(80, 100),
                        var=var,
                        use_sigma2=False,
                        time_vals=time_vals,
                    )

                    for coef in gruan_unc_coefs:
                        coef_suffix = "" if coef == 1.0 else f"_{coef}"

                        # 2a. Fixed total measurement uncertainty (_uc), no bias
                        meas_unc_total = uc_2sigma * coef
                        meas_sigma2_total = (0.5 * meas_unc_total) ** 2

                        ssm_fixed_uc = fixed_cls(obs, meas_sigma2_total)
                        results_fixed_uc = ssm_fixed_uc.fit(
                            maxiter=200, method=opt, disp=True
                        )
                        fixed_uc_name = ssm_fixed_uc.__class__.__name__

                        report_smoothing_goodness(
                            results=results_fixed_uc,
                            observations=obs,
                            ssm_class=fixed_cls,
                            measurement_unc=meas_unc_total,
                            path=_build_report_path(
                                REPORT_ROOT,
                                pid,
                                var,
                                fixed_uc_name,
                                opt,
                                f"fixed_uc{coef_suffix}",
                            ),
                            plot=False,
                            zoom=ZOOM,
                            var=var,
                            use_sigma2=True,
                            time_vals=time_vals,
                        )

                        # 2b. Fixed uncorrelated measurement uncertainty (_uc_ucor), no bias
                        # Skipped when _uc == _uc_ucor (e.g. wind components) to avoid duplicate runs
                        if not uc_equals_ucor:
                            meas_unc_ucor = ucor_2sigma * coef
                            meas_sigma2_ucor = (0.5 * meas_unc_ucor) ** 2

                            ssm_fixed_ucor = fixed_cls(obs, meas_sigma2_ucor)
                            results_fixed_ucor = ssm_fixed_ucor.fit(
                                maxiter=200, method=opt, disp=True
                            )
                            fixed_ucor_name = ssm_fixed_ucor.__class__.__name__

                            report_smoothing_goodness(
                                results=results_fixed_ucor,
                                observations=obs,
                                ssm_class=fixed_cls,
                                measurement_unc=meas_unc_ucor,
                                path=_build_report_path(
                                    REPORT_ROOT,
                                    pid,
                                    var,
                                    fixed_ucor_name,
                                    opt,
                                    f"fixed_uc_ucor{coef_suffix}",
                                ),
                                plot=False,
                                zoom=ZOOM,
                                var=var,
                                use_sigma2=True,
                                time_vals=time_vals,
                            )
                        else:
                            meas_unc_ucor = meas_unc_total
                            meas_sigma2_ucor = meas_sigma2_total

                        # 3. Fixed uncorrelated measurement uncertainty (_uc_ucor) + bias amplitude (_uc_cor)
                        if has_nonzero_bias:
                            ssm_bias = bias_cls(
                                obs, meas_sigma2_ucor, bias_magnitude=bias_magnitude
                            )
                            results_bias = ssm_bias.fit(
                                maxiter=200, method=opt, disp=True
                            )
                            bias_model_name = ssm_bias.__class__.__name__

                            report_smoothing_goodness(
                                results=results_bias,
                                observations=obs,
                                ssm_class=bias_cls,
                                measurement_unc=meas_unc_ucor,
                                path=_build_report_path(
                                    REPORT_ROOT,
                                    pid,
                                    var,
                                    bias_model_name,
                                    opt,
                                    f"fixed_uc_ucor_bias_uc_cor{coef_suffix}",
                                ),
                                plot=False,
                                zoom=ZOOM,
                                var=var,
                                model_kwargs={"bias_magnitude": bias_magnitude},
                                use_sigma2=True,
                                bias_scale=bias_magnitude,
                                time_vals=time_vals,
                            )