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
    print("[Test a] Zero bias_magnitude reduces to plain model")
    zero = FixedMeasBiasLLT(y, measurement_sigma2=s2, bias_magnitude=np.zeros(n))
    plain = FixedMeasLLT(y, measurement_sigma2=s2)
    for p in (true_state, np.array([0.5, 0.05])):
        ll_zero = zero.loglike(p)
        ll_plain = plain.loglike(p)
        np.testing.assert_allclose(ll_zero, ll_plain, rtol=1e-8)
        print(f"  params={p} -> loglike zero={ll_zero:.6f}, plain={ll_plain:.6f} (diff={abs(ll_zero - ll_plain):.2e})")
    sm_zero = zero.smooth(true_state).smoothed_state[:2]
    sm_plain = plain.smooth(true_state).smoothed_state
    np.testing.assert_allclose(sm_zero, sm_plain, atol=1e-6)
    print(f"  smoothed state max abs diff at true_state: {np.max(np.abs(sm_zero - sm_plain)):.2e}")

    # b. Interface: no extra parameters, one extra state, time-varying matrices
    print("[Test b] Model interface, state dimensions, and time-varying design")
    mb = FixedMeasBiasLLT(y, measurement_sigma2=s2, bias_magnitude=u)
    assert mb.param_names == ["sigma2.level", "sigma2.trend"]
    assert mb.k_states == 3 and mb.bias_index == 2
    assert mb.ssm["design"].shape == (1, 3, n)
    np.testing.assert_allclose(mb.ssm["design"][0, 2], u)
    np.testing.assert_allclose(mb.ssm["design"][0, 0], 1.0)
    np.testing.assert_allclose(mb.ssm["obs_cov"][0, 0], s2)
    print(f"  FixedMeasBiasLLT: param_names={mb.param_names}, k_states={mb.k_states}, bias_index={mb.bias_index}, design_shape={mb.ssm['design'].shape}")
    for cls, k in ((BiasLLL, 1), (BiasLLT, 2), (BiasDetLLT, 2)):
        m = cls(y, bias_magnitude=u)
        assert m.param_names[0] == "sigma2.measurement"
        assert m.k_states == k + 1 and m.bias_index == k
        print(f"  {cls.__name__}: first_param={m.param_names[0]}, k_states={m.k_states}, bias_index={m.bias_index}")

    # c. Bias state is constant over time after smoothing
    print("[Test c] Smoothed bias state is constant across time")
    sb = mb.smooth(true_state).smoothed_state[2]
    np.testing.assert_allclose(sb, sb[0], atol=1e-8)
    max_drift = np.max(np.abs(sb - sb[0]))
    print(f"  sb[0]={sb[0]:.6f}, sb[-1]={sb[-1]:.6f}, max deviation from sb[0]={max_drift:.2e}")

    # d. Independent reference for the local level case: a dense Gaussian
    #    likelihood with an approximately diffuse initial level (P0 = 1e8).
    #    The diffuse constant is the same with and without bias, so the
    #    DIFFERENCE of log-likelihoods must agree with the Kalman filter.
    print("[Test d] Log-likelihood difference vs. dense Gaussian reference (local level)")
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
    np.testing.assert_allclose(kf_diff, ref_diff, atol=1e-3)
    print(f"  n_sub={m_}, q={q}: dense_diff={ref_diff:.6f}, kalman_diff={kf_diff:.6f}, abs_err={abs(kf_diff - ref_diff):.2e}")

    # e. Input validation
    print("[Test e] Input validation rejects mismatched length and negative bias_magnitude")
    cases = [
        ("wrong length (u[:-1])", u[:-1]),
        ("negative values (-u)", -u),
    ]
    for desc, bad in cases:
        try:
            FixedMeasBiasLLT(y, measurement_sigma2=s2, bias_magnitude=bad)
        except ValueError as exc:
            print(f"  rejected {desc} with ValueError: {exc}")
        else:
            raise AssertionError(f"bad bias_magnitude ({desc}) not rejected")

    # f. Posterior consistency: at the true parameters the smoother gives the
    #    exact posterior of delta, so the truth must lie within a few
    #    posterior standard deviations (failure probability ~ 6e-5).
    print("[Test f] Posterior consistency for bias state delta")
    sm_res = mb.smooth(true_state)
    est = sm_res.smoothed_state[2, 0]
    sd = np.sqrt(sm_res.smoothed_state_cov[2, 2, 0])
    z_score = abs(est - delta_true) / sd
    assert abs(est - delta_true) < 4 * sd
    print(f"  delta_true={delta_true:.4f}, est={est:.4f}, sd={sd:.4f}, |est - true|/sd={z_score:.2f} (< 4.0)")

    # g. Fit runs end to end and keeps the parameter vector short
    print("[Test g] End-to-end MLE fit")
    res = mb.fit(disp=False)
    assert len(res.params) == 2 and np.all(res.params > 0)
    print(f"  converged={res.mle_retvals.get('converged', 'n/a')}, n_params={len(res.params)}")
    print(f"  true_state  : {true_state}")
    print(f"  fitted_state: {np.round(res.params, 4)}")

    print("All checks passed.")