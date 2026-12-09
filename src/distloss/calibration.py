"""GR-KL, steps 1 and 2: calibrate the teacher on its training residuals and compute the gate.

For one split (training and validation windows with the teacher's centre mu and native dispersion d) and one
family, two distributions are fitted by maximum likelihood on the training residuals: the teacher's,
r = y - mu with s^2 = c0^2 + (cw s_w)^2 + (cd d)^2, and persistence's, r = y - y_last with
s^2 = c0^2 + (cw s_w)^2. The gate of every pair is g = p_T(y) / (p_T(y) + p_R(y)).
"""

import torch  # noqa: F401  (before numpy: see distloss/__init__.py)

import numpy as np
from scipy.special import expit

from distloss.config import MIN_CONTEXT
from distloss.losses import fit_residuals, residual_logpdf
from distloss.models import EPS_SD

FAMILIES = ("normal", "laplace", "jsu")


def window_inputs(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(s_w, last value) of windows X (N, T): the standard deviation of their last 30 steps (the scale covariate of the
    calibration, as in the article; the students normalise with the whole window, see distloss.models) and the
    persistence forecast."""
    last = X[:, -MIN_CONTEXT:].astype(np.float64)
    return last.std(1) + EPS_SD, last[:, -1:]


def fit_teacher(split: dict, family: str) -> dict:
    """The calibration of one family on a split (X_tr, y_tr, mu_tr, d_tr and the same for _va).

    Returns th and thR (the fits of the teacher and of persistence, (H, 6) each), and on both sides the teacher's
    centre, its calibrated scale and the gate: mu_tr, s_tr, g_tr, mu_va, s_va, g_va. Also the validation
    log-likelihoods per error, ll_teacher_va and ll_persistence_va (N, H), used by the calibration summary.
    """
    ytr, yva = split["y_tr"].astype(np.float64), split["y_va"].astype(np.float64)
    (sw_tr, last_tr), (sw_va, last_va) = window_inputs(split["X_tr"]), window_inputs(split["X_va"])
    zt, zv = np.zeros_like(ytr), np.zeros_like(yva)
    mt, dt, mv, dv = (split[k].astype(np.float64) for k in ("mu_tr", "d_tr", "mu_va", "d_va"))
    thR = fit_residuals(ytr - last_tr, sw_tr, zt, family)
    lR_tr, _ = residual_logpdf(thR, ytr - last_tr, sw_tr, zt, family)
    lR_va, _ = residual_logpdf(thR, yva - last_va, sw_va, zv, family)
    th = fit_residuals(ytr - mt, sw_tr, dt, family)
    lT_tr, s_tr = residual_logpdf(th, ytr - mt, sw_tr, dt, family)
    lT_va, s_va = residual_logpdf(th, yva - mv, sw_va, dv, family)
    return dict(th=th, thR=thR, mu_tr=mt, s_tr=s_tr, g_tr=expit(lT_tr - lR_tr), mu_va=mv, s_va=s_va,
                g_va=expit(lT_va - lR_va), ll_teacher_va=lT_va, ll_persistence_va=lR_va)


#: the arrays of a fit that the cache keeps (training needs these; the log-likelihoods are diagnostics)
FIT_KEYS = ("th", "thR", "mu_tr", "s_tr", "g_tr", "mu_va", "s_va", "g_va")
