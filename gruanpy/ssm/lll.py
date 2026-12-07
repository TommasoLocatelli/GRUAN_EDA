from local_model import _LocalModel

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