import numpy as np
import statsmodels.api as sm

from gruanpy.ssm.local_model import _LocalModel

class UnivariateLLT(_LocalModel):
    """
    Univariate Local Linear Trend Model (LLT)
    obs_t   = level_t + eps_t                       eps_t  ~ N(0, sigma2_meas)
    level_t = level_{t-1} + trend_{t-1} + eta_t     eta_t  ~ N(0, sigma2_level)
    trend_t = trend_{t-1} + zeta_t                  zeta_t ~ N(0, sigma2_trend)
    """
    _design = [1.0, 0.0]
    _transition = [[1.0, 1.0], [0.0, 1.0]]
    _state_param_names = ("sigma2.level", "sigma2.trend")

    def _state_start_params(self, v):
        return [0.1 * v, 0.01 * v]

    def _set_state_cov(self, p):
        self.ssm["state_cov", 0, 0] = p[0]
        self.ssm["state_cov", 1, 1] = p[1]


if __name__ == "__main__":
    # ---- synthetic data with known parameters ----------------------
    rng = np.random.default_rng(0)
    n = 2000
    true = {"sigma2.measurement": 1.0, "sigma2.level": 0.1, "sigma2.trend": 0.01}
    p_true = np.array(list(true.values()))

    eta = rng.normal(0, np.sqrt(true["sigma2.level"]), n)
    zeta = rng.normal(0, np.sqrt(true["sigma2.trend"]), n)
    trend = np.cumsum(zeta)
    trend_prev = np.concatenate([[0.0], trend[:-1]])   # level_t uses trend_{t-1}
    level = np.cumsum(trend_prev + eta)
    y = level + rng.normal(0, np.sqrt(true["sigma2.measurement"]), n)

    # ---- fit custom model and statsmodels reference ----------------
    model = UnivariateLLT(y)
    ref_model = sm.tsa.UnobservedComponents(y, level="local linear trend")
    mine = model.fit(disp=False)
    ref = ref_model.fit(disp=False)

    # ---- report ----------------------------------------------------
    print("true      :", p_true)
    print("mine      :", np.round(mine.params, 4))
    print("reference :", np.round(ref.params, 4))
    print("llf       : mine = %.4f, reference = %.4f" % (mine.llf, ref.llf))

    # ---- checks ----------------------------------------------------
    # 1. Same parameter estimates (order: measurement/irregular, level, trend).
    #    The trend variance is small and flat in the likelihood, so allow
    #    a small absolute tolerance on top of the relative one.
    np.testing.assert_allclose(mine.params, ref.params, rtol=5e-2, atol=1e-3)

    # 2. Same smoothed level and slope
    np.testing.assert_allclose(
        mine.smoothed_state[0], ref.smoothed_state[0], rtol=1e-2, atol=5e-2
    )
    np.testing.assert_allclose(
        mine.smoothed_state[1], ref.smoothed_state[1], rtol=1e-2, atol=5e-2
    )

    # 3. Estimates in the right ballpark of the truth. Tolerances widen from
    #    measurement to level to trend, since variances of latent components
    #    are progressively harder to identify.
    rtols = np.array([0.2, 0.5, 1.0])
    rel_err = np.abs(mine.params - p_true) / p_true
    print("relative error vs truth:", np.round(rel_err, 3))
    assert np.all(rel_err <= rtols), f"estimates too far from truth: {rel_err} > {rtols}"

    # 4. Log-likelihoods differ only by a constant (exact diffuse vs
    #    approximate diffuse + burn). Evaluate both at identical parameters.
    test_params = [
        p_true,
        np.array([0.5, 0.05, 0.005]),
        np.array([2.0, 0.5, 0.05]),
        np.asarray(ref.params),
    ]
    offsets = np.array([
        ref_model.loglike(p) - model.loglike(p) for p in test_params
    ])
    print("llf offsets (ref - mine):", np.round(offsets, 6))
    np.testing.assert_allclose(offsets, offsets[0], atol=1e-3)

    # 5. Fitted parameters are a local maximum for both likelihoods:
    #    multiplicative perturbations must lower both log-likelihoods.
    for i in range(len(p_true)):
        for factor in (0.8, 1.25):
            p = np.asarray(mine.params).copy()
            p[i] *= factor
            assert model.loglike(p) < model.loglike(mine.params)
            assert ref_model.loglike(p) < ref_model.loglike(ref.params)

    print("All checks passed.")