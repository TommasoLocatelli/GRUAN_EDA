"""Example SSM fitting and smoothing diagnostics across MLE, fixed-uncertainty, and bias variants."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

import gruanpy as gp
from gruanpy.ssm.detllt import DeterministicLevelLLT
from gruanpy.ssm.lll import UnivariateLLL
from gruanpy.ssm.llt import UnivariateLLT
from gruanpy.ssm.meas_bias import (
    FixedMeasBiasDetLLT,
    FixedMeasBiasLLL,
    FixedMeasBiasLLT,
)
from gruanpy.ssm.meas_unc import FixedMeasDetLLT, FixedMeasLLL, FixedMeasLLT
from apps.pblh_unc_v1.ssm_fit_report_utils import VAR_TO_UNITS, report_smoothing_goodness
from config import PREPROC_PATHS, RunLayout, SITES, VARIABLES

MODEL_FAMILIES = [
    (UnivariateLLL, FixedMeasLLL, FixedMeasBiasLLL),
    (UnivariateLLT, FixedMeasLLT, FixedMeasBiasLLT),
    (DeterministicLevelLLT, FixedMeasDetLLT, FixedMeasBiasDetLLT),
]

ZOOM = (60, 200)


def _build_report_path(
    root: Path,
    pid: str,
    var: str,
    model_name: str,
    opt: str,
    tag: str,
) -> Path:
    return root / var / f"3.1_ssm_fit_{pid}_{var}_{model_name}_{opt}_{tag}.pdf"


def run_examples(
    site: str = "HKO",
    run_id: str | None = None,
    vars_to_fit: list[str] | None = None,
    optimizers: list[str] | None = None,
    gruan_unc_coefs: list[float] | None = None,
    profile_slice: tuple[int, int] = (1, 2),
    plot: bool = False,
) -> None:
    pkl_path = PREPROC_PATHS[site]
    if not pkl_path.exists():
        raise FileNotFoundError(f"Preprocessed pickle not found for {site}: {pkl_path}")

    layout = RunLayout(run_id=run_id) if run_id else RunLayout()
    report_root = layout.report_dir("3.1_ssm_fit")

    active_vars = vars_to_fit if vars_to_fit is not None else list(VARIABLES)
    active_opts = optimizers if optimizers is not None else ["powell"]
    coefs = gruanpy_unc_coefs = gruan_unc_coefs if gruan_unc_coefs is not None else [1.0]

    dataset = gp.read_pkl(pkl_path)
    start, stop = profile_slice
    selected_items = list(dataset.items())[start:stop]

    for pid, gdp in selected_items:
        data = gdp.data
        time_vals = data["time"] if "time" in data.columns else None

        for var in tqdm(active_vars, desc=f"{site} PID {pid}"):
            if var not in VAR_TO_UNITS:
                raise KeyError(f"Variable '{var}' missing from VAR_TO_UNITS")
            if var not in data.columns:
                continue

            obs = pd_to_float_array(data[var])
            uc_2sigma = (
                pd_to_float_array(data[f"{var}_uc"])
                if f"{var}_uc" in data.columns
                else np.full_like(obs, np.nan)
            )
            ucor_2sigma = (
                pd_to_float_array(data[f"{var}_uc_ucor"])
                if f"{var}_uc_ucor" in data.columns
                else uc_2sigma.copy()
            )
            uc_equals_ucor = bool(np.allclose(uc_2sigma, ucor_2sigma, equal_nan=True))

            cor_2sigma = (
                pd_to_float_array(data[f"{var}_uc_cor"])
                if f"{var}_uc_cor" in data.columns
                else np.zeros_like(obs, dtype=float)
            )
            bias_magnitude = 0.5 * cor_2sigma
            has_nonzero_bias = bool(np.any(np.isfinite(bias_magnitude) & (bias_magnitude > 0)))

            for opt in active_opts:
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
                            report_root, str(pid), var, mle_model_name, opt, "mle"
                        ),
                        plot=plot,
                        zoom=(80, 100),
                        var=var,
                        use_sigma2=False,
                        time_vals=time_vals,
                    )

                    for coef in coefs:
                        coef_suffix = "" if coef == 1.0 else f"_{coef}"

                        # 2a. Fixed total measurement uncertainty (_uc), no bias
                        meas_unc_total = uc_2sigma * coef
                        meas_sigma2_total = (0.5 * meas_unc_total) ** 2

                        ssm_fixed_uc = fixed_cls(obs, meas_sigma2_total)
                        results_fixed_uc = ssm_fixed_uc.fit(maxiter=200, method=opt, disp=True)
                        fixed_uc_name = ssm_fixed_uc.__class__.__name__

                        report_smoothing_goodness(
                            results=results_fixed_uc,
                            observations=obs,
                            ssm_class=fixed_cls,
                            measurement_unc=meas_unc_total,
                            path=_build_report_path(
                                report_root,
                                str(pid),
                                var,
                                fixed_uc_name,
                                opt,
                                f"fixed_uc{coef_suffix}",
                            ),
                            plot=plot,
                            zoom=ZOOM,
                            var=var,
                            use_sigma2=True,
                            time_vals=time_vals,
                        )

                        # 2b. Fixed uncorrelated measurement uncertainty (_uc_ucor), no bias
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
                                    report_root,
                                    str(pid),
                                    var,
                                    fixed_ucor_name,
                                    opt,
                                    f"fixed_uc_ucor{coef_suffix}",
                                ),
                                plot=plot,
                                zoom=ZOOM,
                                var=var,
                                use_sigma2=True,
                                time_vals=time_vals,
                            )
                        else:
                            meas_unc_ucor = meas_unc_total
                            meas_sigma2_ucor = meas_sigma2_total

                        # 3. Fixed uncorrelated uncertainty + bias amplitude
                        if has_nonzero_bias:
                            ssm_bias = bias_cls(
                                obs, meas_sigma2_ucor, bias_magnitude=bias_magnitude
                            )
                            results_bias = ssm_bias.fit(maxiter=200, method=opt, disp=True)
                            bias_model_name = ssm_bias.__class__.__name__

                            report_smoothing_goodness(
                                results=results_bias,
                                observations=obs,
                                ssm_class=bias_cls,
                                measurement_unc=meas_unc_ucor,
                                path=_build_report_path(
                                    report_root,
                                    str(pid),
                                    var,
                                    bias_model_name,
                                    opt,
                                    f"fixed_uc_ucor_bias_uc_cor{coef_suffix}",
                                ),
                                plot=plot,
                                zoom=ZOOM,
                                var=var,
                                model_kwargs={"bias_magnitude": bias_magnitude},
                                use_sigma2=True,
                                bias_scale=bias_magnitude,
                                time_vals=time_vals,
                            )


def pd_to_float_array(series) -> np.ndarray:
    return np.asarray(series, dtype=float)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 3.1 SSM fit examples.")
    parser.add_argument("--site", default="HKO", choices=SITES)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--vars", nargs="+", default=list(VARIABLES))
    parser.add_argument("--optimizers", nargs="+", default=["powell"])
    parser.add_argument("--coefs", nargs="+", type=float, default=[1.0])
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--stop", type=int, default=2)
    parser.add_argument("--plot", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_examples(
        site=args.site,
        run_id=args.run_id,
        vars_to_fit=args.vars,
        optimizers=args.optimizers,
        gruan_unc_coefs=args.coefs,
        profile_slice=(args.start, args.stop),
        plot=args.plot,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
python -c "import sys; from pathlib import Path; import importlib.util; repo = Path('.').resolve(); pblh = (repo / 'apps/pblh_unc_v1').resolve(); sys.path[:0] = [str(repo), str(pblh)]; spec = importlib.util.spec_from_file_location('fit_ex', pblh / '3.1_ssm_fit_example.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); pre_dir = pblh / 'cache/preprocessed_three_test'; mod.PREPROC_PATHS.update({s: pre_dir / p.name for s, p in mod.PREPROC_PATHS.items()}); mod.run_examples(site='HKO', run_id='three_test', profile_slice=(0, 1), plot=False)"
"""