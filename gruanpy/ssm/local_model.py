import numpy as np
import statsmodels.api as sm

class _LocalModel(sm.tsa.statespace.MLEModel):
    """
    Base class for univariate local-level / local-trend models.

    obs_t   = design @ state_t + eps_t        eps_t ~ N(0, sigma2.measurement)
    state_t = transition @ state_{t-1} + eta_t
    """

    _design = None            # 1D array, length k_states
    _transition = None        # (k_states, k_states)
    _state_param_names = ()   # names of the estimated state variances

    def __init__(self, endog):
        k = len(self._design)
        super().__init__(
            endog,
            k_states=k,
            k_posdef=k,
            initialization="diffuse",
            loglikelihood_burn=0,
        )
        self.ssm["design"] = np.asarray(self._design, dtype=float)
        self.ssm["transition"] = np.asarray(self._transition, dtype=float)
        self.ssm["selection"] = np.eye(k)
        self.ssm["obs_cov"] = np.zeros((1, 1))

    # ---- parameters -------------------------------------------------
    @property
    def param_names(self):
        return ["sigma2.measurement", *self._state_param_names]

    @property
    def start_params(self):
        y = np.asarray(self.endog, dtype=float).ravel()
        v = max(float(np.nanvar(np.diff(y))), 1e-8)
        return [v, *self._state_start_params(v)]

    def _state_start_params(self, v):
        """Start values for the state variances, given v = var(diff(y))."""
        raise NotImplementedError

    def transform_params(self, unconstrained):
        return unconstrained**2

    def untransform_params(self, constrained):
        return constrained**0.5

    # ---- hooks ------------------------------------------------------
    def _set_obs_cov(self, params):
        """Write the measurement variance; return the remaining params."""
        self.ssm["obs_cov", 0, 0] = params[0]
        return params[1:]

    def _set_state_cov(self, p):
        """Write the state covariance from the state parameters."""
        raise NotImplementedError

    def update(self, params, *args, **kwargs):
        params = super().update(params, *args, **kwargs)
        self._set_state_cov(self._set_obs_cov(params))
        return params