import numpy as np
import statsmodels.api as sm

from gruanpy.ssm.local_model import _LocalModel

class UnivariateLLL(_LocalModel):
    """
    Univariate Local Level Model (LLL)
    obs_t   = level_t + eps_t             eps_t ~ N(0, sigma2_meas)
    level_t = level_{t-1} + eta_t         eta_t ~ N(0, sigma2_level)
    """
    _design = [1.0]
    _transition = [[1.0]]
    _state_param_names = ("sigma2.level",)

    def _state_start_params(self, v):
        return [v]

    def _set_state_cov(self, p):
        self.ssm["state_cov", 0, 0] = p[0]

if __name__ == "__main__":
    # ---- synthetic data with known parameters ----------------------
    rng = np.random.default_rng(0)
    n = 2000
    true = {"sigma2.measurement": 1.0, "sigma2.level": 0.25}

    level = np.cumsum(rng.normal(0, np.sqrt(true["sigma2.level"]), n))
    y = level + rng.normal(0, np.sqrt(true["sigma2.measurement"]), n)

    # ---- fit custom model and statsmodels reference ----------------
    model = UnivariateLLL(y)
    ref_model = sm.tsa.UnobservedComponents(y, level="local level")
    mine = model.fit(disp=False)
    ref = ref_model.fit(disp=False)

    # ---- report ----------------------------------------------------
    print("true      :", list(true.values()))
    print("mine      :", np.round(mine.params, 4))
    print("reference :", np.round(ref.params, 4))
    print("llf       : mine = %.4f, reference = %.4f" % (mine.llf, ref.llf))

    # ---- checks ----------------------------------------------------
    # 1. Same parameter estimates (order: measurement/irregular, level)
    np.testing.assert_allclose(mine.params, ref.params, rtol=1e-2)

    # 2. Same smoothed level
    np.testing.assert_allclose(
        mine.smoothed_state[0], ref.smoothed_state[0], rtol=1e-2, atol=1e-2
    )

    # 3. Estimates close to the truth
    np.testing.assert_allclose(mine.params, list(true.values()), rtol=0.15)

    # 4. Log-likelihoods differ only by a constant that does not depend on the
    #    parameters (exact diffuse vs approximate diffuse + burn). Evaluating
    #    both at identical parameters removes optimizer noise.
    test_params = [
        np.array(list(true.values())),
        np.array([0.5, 0.1]),
        np.array([2.0, 1.0]),
        np.asarray(ref.params),
    ]
    offsets = np.array([
        ref_model.loglike(p) - model.loglike(p) for p in test_params
    ])
    print("llf offsets (ref - mine):", np.round(offsets, 6))
    np.testing.assert_allclose(offsets, offsets[0], atol=1e-4)

    # 5. The fitted parameters maximize the likelihood of both models:
    #    perturbing them must lower both log-likelihoods.
    for delta in ([0.05, 0], [-0.05, 0], [0, 0.05], [0, -0.05]):
        p = np.asarray(mine.params) + np.array(delta)
        assert model.loglike(p) < model.loglike(mine.params)
        assert ref_model.loglike(p) < ref_model.loglike(ref.params)

    print("All checks passed.")