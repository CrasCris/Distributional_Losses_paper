"""The distillation losses, trained as in Takamoto et al. (2020).

Loss names (the seven losses of the article and two controls):

    tor                 Teacher Outlier Rejection (Takamoto et al., 2020, Eqs. 2-4)
    batchkl_<family>    batch-level KL between the residual distributions of student and teacher,
                        family in gaussian | laplace | jsu
    grkl_<family>       the gated residual KL, family in gaussian | laplace | jsu
    huber, mse          controls without a teacher, on the observed values (R_s only)

Every loss is ``batch_loss(name, out, y, mu, s, w, eps, shape)`` with ``out = (R_s, R_d, sigma)`` of the student
(``distloss.models``), ``y`` the observed values, ``mu`` the teacher's centre, ``s`` the calibrated teacher scale and
``w`` the gate (GR-KL only), ``eps`` the TOR threshold and ``shape`` the Johnson SU shape of GR-KL with that family.

Takamoto's two-head scheme for every loss with a teacher: the loss of the row trains R_s (and, for GR-KL, the
dispersion), and R_d imitates the teacher with Takamoto's L_D = mean |R_d - mu| (Eq. 4, c_D = 1); the forecast is
(R_s + R_d) / 2. TOR is Eq. 2 + Eq. 4 with c_TOR = c_D = 1, f = sqrt|.| and ONE threshold (Eq. 3) for all the horizon
steps, computed on the teacher's training residuals of every step pooled (B = 128, alpha = 1).

The numerical guards of the batch KL (smooth absolute value, floors) are documented where they are applied; they come
from the original implementation unchanged.
"""

import torch  # noqa: I001  (torch before numpy: see distloss/__init__.py)
import torch.nn.functional as F

import numpy as np

from distloss.config import BATCH_SIZE

HUBER_DELTA = 1.0
LAMBDA = 1.0                      # weight of the gated KL term of GR-KL
EPS = 1e-6

BATCHKL_FAMILY = {"batchkl_gaussian": "normal", "batchkl_laplace": "laplace", "batchkl_jsu": "jsu"}
GRKL_FAMILY = {"grkl_gaussian": "normal", "grkl_laplace": "laplace", "grkl_jsu": "jsu"}
NO_TEACHER = ("huber", "mse")
#: the seven losses compared in the article, in the order of its tables
SEVEN_LOSSES = ["tor", "batchkl_gaussian", "batchkl_laplace", "batchkl_jsu", "grkl_gaussian", "grkl_laplace", "grkl_jsu"]
ALL_LOSSES = ["tor", *BATCHKL_FAMILY, *GRKL_FAMILY, *NO_TEACHER]


# ── TOR ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def tor_threshold(y_col, mu_col, alpha: float = 1.0, batch_size: int = BATCH_SIZE) -> float:
    """TOR threshold of one horizon step: sigma sqrt(-2 ln(sqrt(2 pi) sigma alpha / B)), sigma = 1.4826 MAD of the
    teacher's residuals y - mu on the training windows."""
    xi = np.asarray(y_col).reshape(-1) - np.asarray(mu_col).reshape(-1)
    sigma = 1.4826 * np.median(np.abs(xi - np.median(xi)))
    inner = np.clip(np.sqrt(2.0 * np.pi) * sigma * alpha / (batch_size + 1e-12), 1e-12, 1.0 - 1e-12)
    return float(sigma * np.sqrt(-2.0 * np.log(inner)))


def tor_threshold_pooled(y_train, mu_train, alpha: float = 1.0, batch_size: int = BATCH_SIZE) -> np.ndarray:
    """Takamoto's Eq. 3 once, on the teacher's residuals of every horizon step pooled, repeated for the H steps:
    (H,) float32, all equal."""
    y = np.asarray(y_train).reshape(len(y_train), -1)
    mu = np.asarray(mu_train).reshape(len(mu_train), -1)
    return np.full(y.shape[1], tor_threshold(y.reshape(-1), mu.reshape(-1), alpha, batch_size), dtype=np.float32)


def imitation(rd, mu):
    """Takamoto's L_D (Eq. 4): mean |R_d - mu|."""
    return torch.abs(rd - mu).mean()


def tor_loss(rs, rd, y, mu, eps):
    """(R_s - y)^2 where |y - mu| < eps, sqrt|R_s - mu| elsewhere (Eq. 2), plus L_D (Eq. 4, c_TOR = c_D = 1)."""
    err = torch.abs(y - mu)
    loss_c = (rs - y).pow(2)
    loss_o = torch.sqrt((rs - mu).abs() + 1e-6)
    return torch.where(err < eps, loss_c, loss_o).mean() + torch.abs(rd - mu).mean()


# ── batch KL: Gaussian, Laplace ──────────────────────────────────────────────────────────────────────────────────

def soft_abs(x, eps: float = EPS):
    """sqrt(x^2 + eps^2): |x| within eps, bounded away from 0 and differentiable everywhere."""
    return torch.sqrt(x * x + eps * eps)


def _mle_normal(x):
    mu = x.mean(dim=0)
    var = ((x - mu) ** 2).mean(dim=0)
    return mu, torch.sqrt(var + EPS * EPS)


def _mle_laplace(x):
    # torch.quantile interpolates, so even batches keep a gradient through the median
    mu = torch.quantile(x, 0.5, dim=0)
    return mu, soft_abs(x - mu).mean(dim=0)


def batch_kl(resid_s, resid_t, family: str):
    """KL(fit(resid_s) || fit(resid_t)), one fit by maximum likelihood per horizon step and family, averaged over
    the steps. resid (B, H)."""
    if family == "normal":
        mu0, s0 = _mle_normal(resid_s)
        mu1, s1 = _mle_normal(resid_t)
        return (torch.log(s1 / s0) + (s0 ** 2 + (mu0 - mu1) ** 2) / (2.0 * s1 ** 2) - 0.5).mean()
    if family == "laplace":
        mu0, b0 = _mle_laplace(resid_s)
        mu1, b1 = _mle_laplace(resid_t)
        d = soft_abs(mu0 - mu1)
        return (torch.log(b1 / b0) + d / b1 + (b0 / b1) * torch.exp(-d / b0) - 1.0).mean()
    raise ValueError(f"unknown family {family!r}")


# ── Johnson SU ───────────────────────────────────────────────────────────────────────────────────────────────────
# X = xi + lam sinh((Z - gamma) / delta), Z ~ N(0, 1). Expectations over Z use a trapezoid in v with
# Z = Z* + eps sinh(v): the nodes crowd where the integrand bends (48 nodes: error below 1e-3 against adaptive
# quadrature for the ratios of scales met in training).

JSU_NODES = 48
JSU_REACH = 10.0
_HALF_LOG_2PI = 0.5 * float(np.log(2.0 * np.pi))


def _jsu_logf(x, g, d, xi, lam):
    """log-density of a Johnson SU at x; hypot keeps 1 + z^2 finite in float32."""
    z = (x - xi) / lam
    return (torch.log(d / lam) - _HALF_LOG_2PI - torch.log(torch.hypot(torch.ones_like(z), z))
            - 0.5 * (g + d * torch.asinh(z)) ** 2)


def _jsu_cross(rho, u, g, d, xi, lam, nodes: int = JSU_NODES):
    """E over the teacher of the student's standardised log-density, per pair, from rho = s_T / sigma_S and
    u = (mu_T - mu_S) / sigma_S (N, H) and the shape (H,). The nodes carry no gradient."""
    g, d, xi, lam = (p.unsqueeze(-1) for p in (g, d, xi, lam))
    with torch.no_grad():
        a = ((xi[..., 0] - u) / rho - xi[..., 0]) / lam[..., 0]
        zs = g[..., 0] + d[..., 0] * torch.asinh(a)
        eps = (d[..., 0] / (rho * torch.hypot(torch.ones_like(a), a))).clamp(2e-3, 1.0)
        far = zs.abs() > 5.0
        zs, eps = torch.where(far, torch.zeros_like(zs), zs), torch.where(far, torch.ones_like(eps), eps)
        v0, v1 = torch.asinh((-JSU_REACH - zs) / eps), torch.asinh((JSU_REACH - zs) / eps)
        v = v0.unsqueeze(-1) + (v1 - v0).unsqueeze(-1) * torch.linspace(0.0, 1.0, nodes, dtype=u.dtype, device=u.device)
        Z = zs.unsqueeze(-1) + eps.unsqueeze(-1) * torch.sinh(v)
        wq = eps.unsqueeze(-1) * torch.cosh(v) * torch.exp(-0.5 * Z * Z)
        wq[..., 0] *= 0.5
        wq[..., -1] *= 0.5
        wq = wq / wq.sum(-1, keepdim=True)
        n = xi + lam * torch.sinh((Z - g) / d)
    x = u.unsqueeze(-1) + rho.unsqueeze(-1) * n
    return (wq * _jsu_logf(x, g, d, xi, lam)).sum(-1)


class JSUShape:
    """A standardised Johnson SU per horizon step (gamma, delta, xi, lam), shared by teacher and student."""

    def __init__(self, gamma, delta, xi, lam):
        self.p = [torch.as_tensor(np.asarray(v, dtype=np.float64)) for v in (gamma, delta, xi, lam)]
        one = torch.ones(1, len(self.p[0]), dtype=torch.float64)
        self.negent = _jsu_cross(one, 0.0 * one, *self.p)[0]          # E_f[log f], so that KL(f || f) = 0

    def like(self, t):
        """(gamma, delta, xi, lam, negent) in the dtype and on the device of t."""
        return [v.to(dtype=t.dtype, device=t.device) for v in self.p + [self.negent]]

    def logpdf(self, z):
        """log-density of the standardised shape at z (N, H)."""
        return _jsu_logf(z, *self.like(z)[:4])


def kl_normal(mu_t, s_t, mu_s, s_s):
    """KL(N(mu_t, s_t^2) || N(mu_s, s_s^2)), elementwise."""
    return torch.log(s_s / s_t) + (s_t ** 2 + (mu_t - mu_s) ** 2) / (2.0 * s_s ** 2) - 0.5


def kl_laplace(mu_t, b_t, mu_s, b_s):
    """KL(Laplace(mu_t, b_t) || Laplace(mu_s, b_s)), elementwise."""
    d = soft_abs(mu_t - mu_s)
    return torch.log(b_s / b_t) + d / b_s + (b_t / b_s) * torch.exp(-d / b_t) - 1.0


def kl_jsu(mu_t, s_t, mu_s, s_s, shape: JSUShape):
    """KL between mu + sigma X of the same JSUShape (teacher first, student second), elementwise."""
    g, d, xi, lam, negent = shape.like(mu_t)
    return negent + torch.log(s_s / s_t) - _jsu_cross(s_t / s_s, (mu_t - mu_s) / s_s, g, d, xi, lam)


# ── batch KL with a Johnson SU: Levenberg-Marquardt fit, implicit-function gradient ──────────────────────────────

JSU_BATCH_ITERS = 60
_JB_LO = (-5.0, float(np.log(0.1)), -1e6, float(np.log(1e-4)))
_JB_HI = (5.0, float(np.log(10.0)), 1e6, float(np.log(1e4)))


def _jsu_batch_derivs(th, x, hess: bool = True):
    """Mean -log-likelihood of the rows of x (P, N) under the Johnson SU th (P, 4) = (gamma, log delta, xi,
    log lam), its gradient (P, 4) and, with hess, its Hessian (P, 4, 4), in closed form."""
    g, D, xi, L = (v.unsqueeze(-1) for v in th.unbind(-1))
    d, lam = torch.exp(D), torch.exp(L)
    z = (x - xi) / lam
    S2 = 1.0 + z * z
    S = torch.sqrt(S2)
    A = torch.asinh(z)
    q = g + d * A
    f = -(D - L - 0.5 * torch.log(S2) - 0.5 * q * q).mean(-1) + _HALF_LOG_2PI
    lz = -z / S2 - q * d / S
    G = -torch.stack([-q, 1.0 - q * d * A, -lz / lam, -1.0 - z * lz], -1).mean(-2)
    if not hess:
        return f, G, None
    lzz = -(1.0 - z * z) / (S2 * S2) - d * d / S2 + q * d * z / (S2 * S)
    lDz = -d * (d * A + q) / S
    h = [[-torch.ones_like(z), -d * A, d / (S * lam), d * z / S],
         [None, -d * A * (q + d * A), -lDz / lam, -z * lDz],
         [None, None, lzz / (lam * lam), (z * lzz + lz) / lam],
         [None, None, None, z * lz + z * z * lzz]]
    H = torch.empty(th.shape[0], 4, 4, dtype=x.dtype, device=x.device)
    for i in range(4):
        for j in range(i, 4):
            H[:, i, j] = H[:, j, i] = -h[i][j].mean(-1)
    return f, G, H


def fit_jsu_batch(x, iters: int = JSU_BATCH_ITERS, tol: float = 1e-7):
    """(th* (P, 4), active (P, 4)): the Johnson SU of maximum likelihood of each row of x (P, N), without
    gradient, fitted on the rows standardised by their median and MAD; ``active`` marks coordinates at a bound."""
    with torch.no_grad():
        x = x.detach()
        med = x.median(-1, keepdim=True).values
        mad = (x - med).abs().median(-1, keepdim=True).values.clamp_min(1e-9)
        u = (x - med) / mad
        P = x.shape[0]
        lo, hi = (torch.tensor(b, dtype=x.dtype, device=x.device) for b in (_JB_LO, _JB_HI))
        d0 = 1.5
        th = torch.tensor([0.0, np.log(d0), 0.0, -np.log(np.sinh(0.6745 / d0))], dtype=x.dtype,
                          device=x.device).repeat(P, 1)
        f, G, H = _jsu_batch_derivs(th, u)
        mu = torch.full((P,), 1e-3, dtype=x.dtype, device=x.device)
        eye = torch.eye(4, dtype=x.dtype, device=x.device)
        for _ in range(iters):
            step, info = torch.linalg.solve_ex(H + mu[:, None, None] * eye, G)
            cand = torch.minimum(torch.maximum(th - step, lo), hi)
            fc, Gc, Hc = _jsu_batch_derivs(cand, u)
            ok = (info == 0) & torch.isfinite(fc) & (fc < f)
            th = torch.where(ok[:, None], cand, th)
            f, G, H = torch.where(ok, fc, f), torch.where(ok[:, None], Gc, G), torch.where(ok[:, None, None], Hc, H)
            mu = torch.where(ok, mu * 0.3, mu * 4.0).clamp(1e-10, 1e10)
            free = ~(((th <= lo) & (G > 0)) | ((th >= hi) & (G < 0)))
            if bool(((G * free).abs().amax(-1) < tol).all()):
                break
        active = ~free
        th = torch.stack([th[:, 0], th[:, 1], med[:, 0] + mad[:, 0] * th[:, 2], th[:, 3] + torch.log(mad[:, 0])], -1)
    return th, active


def jsu_batch_mle(x):
    """The Johnson SU of maximum likelihood of each row of x (P, 4), with the derivative of the estimate with
    respect to x by the implicit function theorem (one Newton step from the solution)."""
    th, active = fit_jsu_batch(x)
    if not x.requires_grad:
        return th
    _, G, H = _jsu_batch_derivs(th, x)
    H = H.detach()
    eye = torch.eye(4, dtype=x.dtype, device=x.device)
    m = (~active).to(x.dtype)
    H = H * m[:, :, None] * m[:, None, :] + eye * (1.0 - m)[:, :, None]
    return th - torch.linalg.solve(H, (G * m).unsqueeze(-1)).squeeze(-1)


def _logcosh(u):
    a = u.abs()
    return a + torch.log1p(torch.exp(-2.0 * a)) - float(np.log(2.0))


def _clustered(zs, eps, nodes: int = JSU_NODES):
    """Nodes (P, n) and weights (P, n) of the clustered trapezoid for E over Z ~ N(0, 1), crowded at zs."""
    with torch.no_grad():
        far = zs.abs() > 5.0
        zs, eps = torch.where(far, torch.zeros_like(zs), zs), torch.where(far, torch.ones_like(eps), eps)
        v0, v1 = torch.asinh((-JSU_REACH - zs) / eps), torch.asinh((JSU_REACH - zs) / eps)
        v = v0.unsqueeze(-1) + (v1 - v0).unsqueeze(-1) * torch.linspace(0.0, 1.0, nodes, dtype=zs.dtype,
                                                                       device=zs.device)
        Z = zs.unsqueeze(-1) + eps.unsqueeze(-1) * torch.sinh(v)
        w = eps.unsqueeze(-1) * torch.cosh(v) * torch.exp(-0.5 * Z * Z)
        w[..., 0] *= 0.5
        w[..., -1] *= 0.5
        return Z, w / w.sum(-1, keepdim=True)


def kl_jsu_pair(thS, thT, nodes: int = JSU_NODES):
    """KL(JSU(thS) || JSU(thT)) per row, th (P, 4), two shapes of their own."""
    gS, DS, xS, LS = thS.unbind(-1)
    gT, DT, xT, LT = thT.unbind(-1)
    dS, lS, dT, lT = torch.exp(DS), torch.exp(LS), torch.exp(DT), torch.exp(LT)
    Z, w = _clustered(gS.detach(), dS.detach().clamp(2e-3, 1.0), nodes)
    negent = -_HALF_LOG_2PI - 0.5 + DS - LS - (w * _logcosh((Z - gS[:, None]) / dS[:, None])).sum(-1)
    with torch.no_grad():
        a = (xT + lT * torch.sinh(-gT / dT) - xS) / lS
        zs = gS + dS * torch.asinh(a)
        eps = (dS * (lT / lS) / torch.hypot(torch.ones_like(a), a)).clamp(2e-3, 1.0)
    Z, w = _clustered(zs.detach(), eps.detach(), nodes)
    X = xS[:, None] + lS[:, None] * torch.sinh((Z - gS[:, None]) / dS[:, None])
    zT = (X - xT[:, None]) / lT[:, None]
    logpT = ((DT - LT)[:, None] - _HALF_LOG_2PI - torch.log(torch.hypot(torch.ones_like(zT), zT))
             - 0.5 * (gT[:, None] + dT[:, None] * torch.asinh(zT)) ** 2)
    return negent - (w * logpT).sum(-1)


def batch_kl_jsu(resid_s, resid_t):
    """Batch KL with the Johnson SU: per step, KL(fit(resid_s) || fit(resid_t)), averaged; the fits run in float64
    on the CPU."""
    x = torch.cat([resid_s.T, resid_t.T.detach()], 0).double().cpu()
    H = resid_s.shape[1]
    th = jsu_batch_mle(x)
    return kl_jsu_pair(th[:H], th[H:].detach()).mean().to(dtype=resid_s.dtype, device=resid_s.device)


# ── GR-KL, step 1: the teacher's predictive distribution, fitted to its residuals ───────────────────────────────
# Per horizon step, by maximum likelihood on the training residuals r = y - forecast:
#     r = s X,  s^2 = a^2 + (c s_w)^2 + (b d)^2,  X ~ F (location xi, unit scale)
# th = (log a, log c, log b, gamma, log delta, xi); gamma and delta stay at 0 for the Gaussian and the Laplace.

def std_logpdf(z, family: str, g=0.0, dl=1.0):
    """log-density of the standardised family at z (numpy)."""
    if family == "normal":
        return -0.5 * np.log(2.0 * np.pi) - 0.5 * z * z
    if family == "laplace":
        return -np.log(2.0) - np.abs(z)
    return np.log(dl) - 0.5 * np.log(2.0 * np.pi) - 0.5 * np.log1p(z * z) - 0.5 * (g + dl * np.arcsinh(z)) ** 2


def residual_scale(th, sw, d):
    """s of one step for windows of scale sw and teacher dispersion d."""
    a, c, b = np.exp(th[:3])
    return np.sqrt(a * a + (c * sw) ** 2 + (b * d) ** 2)


def residual_nll(th, r, sw, d, family: str = "jsu"):
    """Mean -log likelihood of the residuals r of one step under r = s X."""
    s = residual_scale(th, sw, d)
    return -np.mean(std_logpdf(r / s - th[5], family, th[3], np.exp(th[4])) - np.log(s))


def fit_residuals(r, sw, d, family: str = "jsu"):
    """(H, 6): per step, th of r = s X by maximum likelihood (L-BFGS-B), the best of three starts. r, d (N, H);
    sw (N,); d is zero for a forecaster without a dispersion (persistence)."""
    from scipy import optimize
    shape = [(-5.0, 5.0), (np.log(0.1), np.log(10.0))] if family == "jsu" else [(0.0, 0.0), (0.0, 0.0)]
    bounds = [(-14.0, 3.0), (-14.0, 3.0), (-14.0, 5.0)] + shape + [(-5.0, 5.0)]
    out = []
    for k in range(r.shape[1]):
        rk = r[:, k]
        a0 = np.log(1.4826 * np.median(np.abs(rk - np.median(rk))) + 1e-9)
        best = None
        for th0 in ([a0, np.log(0.3), np.log(0.5), 0.0, 0.0, 0.0], [a0 - 2.0, np.log(0.5), np.log(1.0), 0.0, 0.0, 0.0],
                    [a0, -10.0, -10.0, 0.0, 0.0, 0.0]):
            res = optimize.minimize(residual_nll, np.array(th0), args=(rk, sw, d[:, k], family), method="L-BFGS-B",
                                    bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        out.append(best.x)
    return np.array(out)


def residual_shape(th) -> JSUShape:
    """The JSUShape of a residual fit, shifted to median 0 (the forecast stays the centre), unit scale."""
    g, dl = th[:, 3], np.exp(th[:, 4])
    return JSUShape(g, dl, np.sinh(g / dl), np.ones(len(g)))


def residual_logpdf(th, r, sw, d, family: str = "jsu"):
    """(log density of r (N, H) under the fit th with its location dropped, the scale s (N, H))."""
    s = np.stack([residual_scale(th[k], sw, d[:, k]) for k in range(r.shape[1])], 1)
    if family == "jsu":
        lp = residual_shape(th).logpdf(torch.as_tensor(r / s)).numpy()
    else:
        lp = std_logpdf(r / s, family)
    return lp - np.log(s), s


# ── the loss of a batch ──────────────────────────────────────────────────────────────────────────────────────────

def own_term(name: str, out, y, mu, s, w, eps, shape: JSUShape | None = None):
    """The term of the loss ``name`` that trains R_s (and the dispersion, GR-KL); TOR: Eq. 2 + Eq. 4 whole."""
    rs, rd, sigma = out
    if name == "tor":
        return tor_loss(rs, rd, y, mu, eps)
    if name == "batchkl_jsu":
        return batch_kl_jsu(rs - y, mu - y)
    if name in BATCHKL_FAMILY:
        return batch_kl(rs - y, mu - y, BATCHKL_FAMILY[name])
    if name == "huber":
        return F.huber_loss(rs, y, delta=HUBER_DELTA)
    if name == "mse":
        return F.mse_loss(rs, y)
    hard = F.huber_loss(rs, y, delta=HUBER_DELTA)
    if name == "grkl_gaussian":
        return hard + LAMBDA * (w * kl_normal(mu, s, rs, sigma)).mean()
    if name == "grkl_laplace":
        return hard + LAMBDA * (w * kl_laplace(mu, s, rs, sigma)).mean()
    if name == "grkl_jsu":
        return hard + LAMBDA * (w * kl_jsu(mu, s, rs, sigma, shape)).mean()
    raise ValueError(f"unknown loss {name!r} (one of {ALL_LOSSES})")


def batch_loss(name: str, out, y, mu, s, w, eps, shape: JSUShape | None = None):
    """The loss ``name`` of one batch: its own term plus, for Batch-KL and GR-KL, Takamoto's L_D on R_d (TOR has it
    already; the controls without a teacher have no R_d to train)."""
    loss = own_term(name, out, y, mu, s, w, eps, shape)
    if name == "tor" or name in NO_TEACHER:
        return loss
    return loss + imitation(out[1], mu)
