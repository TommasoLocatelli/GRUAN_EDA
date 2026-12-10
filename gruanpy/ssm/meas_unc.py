import numpy as np
from gruanpy.ssm.lll import UnivariateLLL
from gruanpy.ssm.llt import UnivariateLLT
from gruanpy.ssm.detllt import DeterministicLevelLLT

class FixedMeasurementMixin:
    """
    Time-varying measurement variance known a priori.
    measurement_sigma2: array of VARIANCES, length nobs.
    """

    def __init__(self, endog, measurement_sigma2, **kwargs):
        s = np.asarray(measurement_sigma2, dtype=float).ravel()
        if s.shape[0] != len(endog):
            raise ValueError("measurement_sigma2 must have the same length as endog")
        if np.any(s < 0):
            raise ValueError("measurement_sigma2 must be non-negative")
        super().__init__(endog, **kwargs)     # was super().__init__(endog)
        self.measurement_sigma2 = s
        self.ssm["obs_cov"] = s.reshape(1, 1, -1)

    @property
    def param_names(self):
        return super().param_names[1:]

    @property
    def start_params(self):
        return super().start_params[1:]

    def _set_obs_cov(self, params):
        # obs_cov is fixed at construction; consume no parameters
        return params


def with_fixed_measurement(base_cls):
    return type(f"FixedMeas{base_cls.__name__}", (FixedMeasurementMixin, base_cls), {})


FixedMeasLLL = with_fixed_measurement(UnivariateLLL)
FixedMeasLLT = with_fixed_measurement(UnivariateLLT)
FixedMeasDetLLT = with_fixed_measurement(DeterministicLevelLLT)

if __name__ == "__main__":
    # ---- helpers ---------------------------------------------------
    def assert_raises(exc, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except exc:
            return
        raise AssertionError(f"{fn.__name__} did not raise {exc.__name__}")

    # ---- synthetic LLT data with known state variances and known,
    #      time-varying measurement variances ------------------------
    rng = np.random.default_rng(0)
    n = 2000
    true_state = np.array([0.1, 0.01])                  # sigma2.level, sigma2.trend
    s2 = rng.uniform(0.2, 3.0, n)                       # a priori measurement variances

    eta = rng.normal(0, np.sqrt(true_state[0]), n)
    zeta = rng.normal(0, np.sqrt(true_state[1]), n)
    trend = np.cumsum(zeta)
    trend_prev = np.concatenate([[0.0], trend[:-1]])    # level_t uses trend_{t-1}
    level = np.cumsum(trend_prev + eta)
    y = level + rng.normal(0, np.sqrt(s2))

    model = FixedMeasLLT(y, measurement_sigma2=s2)
    res = model.fit(disp=False)
    print("true  :", true_state)
    print("fitted:", np.round(res.params, 4))

    # 1. Interface: the measurement variance is not a parameter
    assert model.param_names == ["sigma2.level", "sigma2.trend"]
    assert len(model.start_params) == 2
    assert len(res.params) == 2

    # 2. Input validation
    assert_raises(ValueError, FixedMeasLLT, y, s2[:-1])             # wrong length
    assert_raises(ValueError, FixedMeasLLT, y, -np.abs(s2))         # negative variances

    # 3. obs_cov stays time-varying after update (not overwritten by a scalar)
    model.update(res.params)
    np.testing.assert_allclose(model.ssm["obs_cov"][0, 0], s2)

    # 4. Constant variance c must reproduce the base model with
    #    sigma2.measurement = c, at identical parameters (exact, no optimizer)
    c = 1.5
    const_model = FixedMeasLLT(y, measurement_sigma2=np.full(n, c))
    base = UnivariateLLT(y)
    for p in (true_state, np.array([0.5, 0.05]), np.asarray(res.params)):
        np.testing.assert_allclose(
            const_model.loglike(p), base.loglike(np.r_[c, p]), rtol=1e-8
        )
    p = np.asarray(res.params)
    np.testing.assert_allclose(
        const_model.smooth(p).smoothed_state,
        base.smooth(np.r_[c, p]).smoothed_state,
        rtol=1e-8, atol=1e-8,
    )

    # 5. Time-varying wiring: an observation with a huge variance must be
    #    ignored, like a NaN, while the same outlier with its normal variance
    #    must pull the smoothed level.
    t0 = n // 2
    y_out, s2_out = y.copy(), s2.copy()
    y_out[t0], s2_out[t0] = y[t0] + 1e3, 1e12
    y_nan = y.copy()
    y_nan[t0] = np.nan
    y_pull, s2_pull = y.copy(), s2.copy()
    y_pull[t0] += 1e3                                   # outlier, normal variance

    sm_out = FixedMeasLLT(y_out, s2_out).smooth(p).smoothed_state
    sm_nan = FixedMeasLLT(y_nan, s2).smooth(p).smoothed_state
    sm_pull = FixedMeasLLT(y_pull, s2_pull).smooth(p).smoothed_state
    np.testing.assert_allclose(sm_out, sm_nan, atol=1e-4)
    assert np.abs(sm_pull[0, t0] - sm_nan[0, t0]) > 10

    # 6. Estimates in the right ballpark of the truth (explicit per-parameter
    #    tolerances, since assert_allclose only takes a scalar rtol)
    rtols = np.array([0.5, 1.0])
    rel_err = np.abs(res.params - true_state) / true_state
    print("relative error vs truth:", np.round(rel_err, 3))
    assert np.all(rel_err <= rtols), f"estimates too far from truth: {rel_err} > {rtols}"

    # 7. Fitted parameters are a local maximum of the likelihood
    for i in range(len(true_state)):
        for factor in (0.8, 1.25):
            q = np.asarray(res.params).copy()
            q[i] *= factor
            assert model.loglike(q) < model.loglike(res.params)

    print("All checks passed.")