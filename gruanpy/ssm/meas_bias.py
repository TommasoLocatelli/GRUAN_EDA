import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.statespace.initialization import Initialization

from gruanpy.ssm.lll import UnivariateLLL
from gruanpy.ssm.llt import UnivariateLLT
from gruanpy.ssm.detllt import DeterministicLevelLLT
from gruanpy.ssm.meas_unc import with_fixed_measurement

class BiasMixin:
    """
    Adds a constant, noise-free bias state delta ~ N(0, 1), appended after the
    model's own states:
        obs_t = design @ state_t + bias_magnitude_t * delta + eps_t
        delta_t = delta_{t-1}

    bias_magnitude: array of u_cor(x_t), length nobs.
    The bias state index is `self.bias_index` (= number of level/trend states).
    """

    def __init__(self, endog, bias_magnitude):
        k = len(self._design)
        k_states = k + 1

        u = np.asarray(bias_magnitude, dtype=float).ravel()
        if u.shape[0] != len(endog):
            raise ValueError("bias_magnitude must have the same length as endog")
        if np.any(u < 0):
            raise ValueError("bias_magnitude must be non-negative")

        # Bypass _LocalModel.__init__: the number of states differs
        sm.tsa.statespace.MLEModel.__init__(
            self, endog, k_states=k_states, k_posdef=k, loglikelihood_burn=0
        )
        self.bias_magnitude = u
        self.bias_index = k

        design = np.zeros((1, k_states, self.nobs))
        design[0, :k, :] = np.asarray(self._design, dtype=float)[:, None]
        design[0, k, :] = u                          # time-varying coefficient
        self.ssm["design"] = design

        transition = np.eye(k_states)
        transition[:k, :k] = np.asarray(self._transition, dtype=float)
        self.ssm["transition"] = transition

        selection = np.zeros((k_states, k))
        selection[:k, :k] = np.eye(k)                # bias state has no noise
        self.ssm["selection"] = selection

        self.ssm["obs_cov"] = np.zeros((1, 1))

        # Exact diffuse for level/trend, proper N(0, 1) prior for the bias
        init = Initialization(k_states)
        init.set((0, k), "diffuse")
        init.set((k, k_states), "known",
                 constant=np.zeros(1), stationary_cov=np.eye(1))
        self.ssm.initialize(init)


def with_bias(base_cls):
    return type(f"Bias{base_cls.__name__}", (BiasMixin, base_cls), {})


BiasLLL = with_bias(UnivariateLLL)
BiasLLT = with_bias(UnivariateLLT)
BiasDetLLT = with_bias(DeterministicLevelLLT)

# Bias + a priori measurement variance: stack the mixins
FixedMeasBiasLLL = with_fixed_measurement(BiasLLL)
FixedMeasBiasLLT = with_fixed_measurement(BiasLLT)
FixedMeasBiasDetLLT = with_fixed_measurement(BiasDetLLT)

if __name__ == "__main__":
    from gruanpy.ssm.meas_unc import FixedMeasLLL, FixedMeasLLT

    rng = np.random.default_rng(0)

    # ---- synthetic LLT data: known state variances, known time-varying
    #      measurement variances, known bias --------------------------------
    n = 1000
    true_state = np.array([0.1, 0.01])               # sigma2.level, sigma2.trend
    s2 = rng.uniform(0.2, 3.0, n)                    # a priori measurement variances
    u = rng.uniform(0.2, 1.0, n)                     # bias magnitude (given)
    delta_true = rng.normal()                        # delta ~ N(0, 1), as in the model

    trend = np.cumsum(rng.normal(0, np.sqrt(true_state[1]), n))
    trend_prev = np.r_[0.0, trend[:-1]]              # level_t uses trend_{t-1}
    level = np.cumsum(trend_prev + rng.normal(0, np.sqrt(true_state[0]), n))
    y = level + u * delta_true + rng.normal(0, np.sqrt(s2))

    # a. Zero magnitude: the bias state is unobserved, so the model must
    #    reduce exactly to the one without bias.
    zero = FixedMeasBiasLLT(y, measurement_sigma2=s2, bias_magnitude=np.zeros(n))
    plain = FixedMeasLLT(y, measurement_sigma2=s2)
    for p in (true_state, np.array([0.5, 0.05])):
        np.testing.assert_allclose(zero.loglike(p), plain.loglike(p), rtol=1e-8)
    np.testing.assert_allclose(
        zero.smooth(true_state).smoothed_state[:2],
        plain.smooth(true_state).smoothed_state,
        atol=1e-6,
    )

    # b. Interface: no extra parameters, one extra state, time-varying matrices
    mb = FixedMeasBiasLLT(y, measurement_sigma2=s2, bias_magnitude=u)
    assert mb.param_names == ["sigma2.level", "sigma2.trend"]
    assert mb.k_states == 3 and mb.bias_index == 2
    assert mb.ssm["design"].shape == (1, 3, n)
    np.testing.assert_allclose(mb.ssm["design"][0, 2], u)
    np.testing.assert_allclose(mb.ssm["design"][0, 0], 1.0)
    np.testing.assert_allclose(mb.ssm["obs_cov"][0, 0], s2)
    for cls, k in ((BiasLLL, 1), (BiasLLT, 2), (BiasDetLLT, 2)):
        m = cls(y, bias_magnitude=u)
        assert m.param_names[0] == "sigma2.measurement"
        assert m.k_states == k + 1 and m.bias_index == k

    # c. Bias state is constant over time after smoothing
    sb = mb.smooth(true_state).smoothed_state[2]
    np.testing.assert_allclose(sb, sb[0], atol=1e-8)

    # d. Independent reference for the local level case: a dense Gaussian
    #    likelihood with an approximately diffuse initial level (P0 = 1e8).
    #    The diffuse constant is the same with and without bias, so the
    #    DIFFERENCE of log-likelihoods must agree with the Kalman filter.
    m_ = 60
    y_s, s2_s, u_s = y[:m_], s2[:m_], u[:m_]
    q = 0.3
    P0 = 1e8
    idx = np.arange(m_)
    cov_level = P0 + q * np.minimum.outer(idx, idx)  # Cov(L_t, L_s) = P0 + q*min(t, s)

    def dense_ll(cov):
        _, logdet = np.linalg.slogdet(cov)
        return -0.5 * (logdet + y_s @ np.linalg.solve(cov, y_s) + m_ * np.log(2 * np.pi))

    cov_plain = cov_level + np.diag(s2_s)
    cov_bias = cov_plain + np.outer(u_s, u_s)        # delta ~ N(0,1) adds u u'
    ref_diff = dense_ll(cov_bias) - dense_ll(cov_plain)

    kf_bias = FixedMeasBiasLLL(y_s, measurement_sigma2=s2_s, bias_magnitude=u_s)
    kf_plain = FixedMeasLLL(y_s, measurement_sigma2=s2_s)
    kf_diff = kf_bias.loglike([q]) - kf_plain.loglike([q])
    print("loglike difference (dense, Kalman):", round(ref_diff, 6), round(kf_diff, 6))
    np.testing.assert_allclose(kf_diff, ref_diff, atol=1e-3)

    # e. Input validation
    for bad in (u[:-1], -u):
        try:
            FixedMeasBiasLLT(y, measurement_sigma2=s2, bias_magnitude=bad)
        except ValueError:
            pass
        else:
            raise AssertionError("bad bias_magnitude not rejected")

    # f. Posterior consistency: at the true parameters the smoother gives the
    #    exact posterior of delta, so the truth must lie within a few
    #    posterior standard deviations (failure probability ~ 6e-5).
    sm_res = mb.smooth(true_state)
    est = sm_res.smoothed_state[2, 0]
    sd = np.sqrt(sm_res.smoothed_state_cov[2, 2, 0])
    print("bias true / estimated / sd:", round(delta_true, 3), round(est, 3), round(sd, 3))
    assert abs(est - delta_true) < 4 * sd

    # g. Fit runs end to end and keeps the parameter vector short
    res = mb.fit(disp=False)
    assert len(res.params) == 2 and np.all(res.params > 0)
    print("true  :", true_state)
    print("fitted:", np.round(res.params, 4))

    print("All checks passed.")