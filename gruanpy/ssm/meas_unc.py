import numpy as np
from local_model import _LocalModel
from lll import UnivariateLLL
from llt import UnivariateLLT
from detllt import DeterministicLevelLLT

class FixedMeasurementMixin:
    """
    Time-varying measurement variance known a priori.
    measurement_sigma2: array of VARIANCES, length nobs.
    """

    def __init__(self, endog, measurement_sigma2):
        s = np.asarray(measurement_sigma2, dtype=float).ravel()
        if s.shape[0] != len(endog):
            raise ValueError("measurement_sigma2 must have the same length as endog")
        if np.any(s < 0):
            raise ValueError("measurement_sigma2 must be non-negative")
        super().__init__(endog)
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