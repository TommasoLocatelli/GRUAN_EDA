from local_model import _LocalModel

class DeterministicLevelLLT(UnivariateLLT):
    """
    Local Linear Trend with deterministic level (DetLLT)
    obs_t   = level_t + eps_t                       eps_t  ~ N(0, sigma2_meas)
    level_t = level_{t-1} + trend_{t-1}
    trend_t = trend_{t-1} + zeta_t                  zeta_t ~ N(0, sigma2_trend)
    """
    _state_param_names = ("sigma2.trend",)

    def _state_start_params(self, v):
        return [0.01 * v]

    def _set_state_cov(self, p):
        self.ssm["state_cov", 0, 0] = 0.0
        self.ssm["state_cov", 1, 1] = p[0]