"""Disease definitions and Wald intervals."""

import numpy as np
from scipy.stats import norm

PAT = ["NoCMD", "CVD", "HTN", "DM", "CVD+HTN", "CVD+DM", "HTN+DM", "CVD+HTN+DM"]


def wald(beta, se):
    assert np.isfinite(beta) and 0 < se < 10
    return dict(
        ci_low=np.exp(beta - norm.ppf(0.975) * se),
        ci_high=np.exp(beta + norm.ppf(0.975) * se),
        p_value=2 * norm.sf(abs(beta / se)),
    )
