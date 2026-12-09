"""The students: an LSTM and a Neural ODE of about 1,000 parameters, with value heads as in Takamoto et al. (2020).

Architectures (``arch``):

    lstm   one-layer LSTM, 13 hidden units
    ode    Neural ODE: Conv1d(1, 16, 5) encoder (one vector per 5 steps), a reader of 8 heads with an ALiBi recency
           bias whose slopes are learned (log scale, from 2^(-3c/8), c = 1..8), and an autonomous vector field
           Linear(16, 20)-tanh-Linear(20, 16) integrated over [0, 1] with dopri8

Parameters: TOR, Batch-KL and the controls without a teacher use the plain student (LSTM 1 028, ODE 1 035);
GR-KL adds the dispersion floor and a third head (LSTM 1 133, ODE 1 161).

How a student reads a window and forecasts (all losses):

  * a window x is a row of up to 60 values, left-padded with NaN, with at least 30 observed. It is expressed in units
    of the mean m_w and standard deviation s_w of all its observed steps (30 to 60), with no affine parameters and no
    other transformation (RevIN without its affine part);
  * the body (LSTM or ODE) gives a feature h; linear heads give u_k = head_k(h) for the H steps;
  * the heads are read as values, as in Takamoto et al. (2020): R_s = m_w + s_w u_1 and R_d = m_w + s_w u_2
    (no skip connection from the last observed value: u = 0 is the window mean, not persistence);
  * sigma = (softplus(u_2) + 1e-3) s_w is the student's dispersion; GR-KL trains it, with a learned floor a_k per step
    (sigma_S = sqrt(a_k^2 + sigma^2)). Because its second head is that dispersion, GR-KL gets a third head
    R_d = m_w + s_w head_3(h) for the imitation term of Takamoto's Eq. 4;
  * forecast: (R_s + R_d) / 2 for every loss with a teacher (Takamoto's suggestion), R_s for the controls without a
    teacher (there is no R_d to train).

Normalisation. The runs of the article took m_w and s_w from the last 30 steps only and passed the older steps through
asinh. A later pilot (LSTM, TOR and GR-KL Laplace, type-matched corpus, seeds 42-46) gave a lower error with the
statistics of the whole window and no asinh (mean MAE over the five datasets about 2 % lower, 5/5 seeds, with both
losses; removing asinh alone changed nothing), so the students here normalise with the whole window. The GR-KL
calibration of the teacher (distloss.calibration) uses the same s_w.

Implementation note. ``Student`` is the base network and ``TakamotoStudent`` adds GR-KL's third head. They are built in
the order of the original code, so a seed gives the same initial weights as in the runs of the article, and module and
parameter names are the original ones (those checkpoints load, but they were trained with the last-30 + asinh
normalisation).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from torchdiffeq import odeint

from distloss.config import HORIZON

LSTM_UNITS = 13
STEPS_END = 8                     # the solver is asked for 9 points on [0, 1]; only z(1) is used
SIGMA_MIN = 1e-3
EPS_SD = 1e-5
FLOOR_INIT = 0.05                 # initial dispersion floor, in standard deviations of the (z-scored) series
HEADS, REACH = 8, 3.0
#: initial recency slope of each head of the reader, 2^(-3c/8), c = 1..8 (0.771 ... 0.125 per position)
SLOPES = [2.0 ** (-REACH * (c + 1) / HEADS) for c in range(HEADS)]
#: the ODE is first built with these sizes and then given its final ones (see Student.__init__)
BASE_LATENT, BASE_WIDTH = 32, 5
LATENT, WIDTH = 16, 20
ARCHS = ("lstm", "ode")


class ODEFunc(nn.Module):
    """Autonomous vector field dz/dt = f(z); its last layer starts at zero, so z(1) = z(0) at initialisation."""

    def __init__(self, latent: int, width: int):
        super().__init__()
        self.latent, self.width = latent, width
        self.net = nn.Sequential(nn.Linear(latent, width), nn.Tanh(), nn.Linear(width, latent))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, t, h):
        """f(z) (the field does not depend on t)."""
        return self.net(h)


def recency_pool(z: torch.Tensor, weight: torch.Tensor, seen: torch.Tensor, slope: torch.Tensor) -> torch.Tensor:
    """Multi-head attention pooling with a linear recency bias (ALiBi).

    z (B, P, L): one vector per position, oldest first; weight (1, L): content weights, one group per head;
    seen (B, P): False on padding; slope (HEADS,). Each head c pools its L / HEADS coordinates with
    softmax_t(w_c . z_ct - slope_c * age_t); the results are concatenated -> (B, L).
    """
    P = z.shape[1]
    zh = z.reshape(z.shape[0], P, HEADS, -1)
    age = (P - 1 - torch.arange(P, device=z.device)).to(z.dtype)
    head = torch.einsum("bpnd,nd->bpn", zh, weight.reshape(HEADS, -1)) - age[None, :, None] * slope
    head = head.masked_fill(~seen[:, :, None], -1e9)
    a = torch.softmax(head, dim=1)
    return (a[..., None] * zh).sum(dim=1).flatten(1)


class LSTMBody(nn.Module):
    """One-layer LSTM; its last hidden state is the feature of the heads."""

    def __init__(self, units: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=units, batch_first=True)
        self.out_dim = units

    def forward(self, xn):
        """The last hidden state for normalised windows xn (B, T, 1) without padding."""
        out, _ = self.lstm(xn)
        return out[:, -1, :]


class ODEBody(nn.Module):
    """Convolutional encoder, recency reader (``score`` holds its content weights) and the vector field."""

    def __init__(self, latent: int, width: int):
        super().__init__()
        self.encoder = nn.Conv1d(1, latent, kernel_size=5)
        self.score = nn.Linear(latent, 1)
        self.odefunc = ODEFunc(latent, width)
        self.out_dim = latent


class Student(nn.Module):
    """The base network. ``forward(x)`` takes x (B, T, 1), T <= 60, left-padded with NaN, and returns
    (m_w + s_w u_1, m_w + s_w u_2, sigma), each (B, H), in the units of x; with ``feature=True`` also h."""

    def __init__(self, arch: str, horizon: int = HORIZON, floor: bool = False):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(f"unknown architecture {arch!r} (one of {ARCHS})")
        self.arch, self.horizon = arch, horizon
        self.body = LSTMBody(LSTM_UNITS) if arch == "lstm" else ODEBody(BASE_LATENT, BASE_WIDTH)
        self.head_1 = nn.Linear(self.body.out_dim, horizon)
        self.head_2 = nn.Linear(self.body.out_dim, horizon)
        if arch == "ode":
            # The original code built a 32-5-32 ODE first and then replaced these modules; doing the same keeps the
            # stream of random draws, hence the initial weights of every seed, identical to the trained runs.
            b = self.body
            b.encoder = nn.Conv1d(1, LATENT, kernel_size=5)
            b.score = nn.Linear(LATENT, 1)
            b.odefunc = ODEFunc(LATENT, WIDTH)
            b.out_dim = LATENT
            self.head_1, self.head_2 = nn.Linear(LATENT, horizon), nn.Linear(LATENT, horizon)
            self.log_slope = nn.Parameter(torch.log(torch.tensor(SLOPES, dtype=torch.float32)))
        self.floor = floor
        if floor:                     # no random draw: same initial weights with and without the floor
            self.log_floor = nn.Parameter(torch.full((horizon,), math.log(FLOOR_INIT)))

    def summary(self, xn: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """ODE student: the initial state z(0) (B, latent) from the normalised window and its mask (B, T)."""
        b = self.body
        z = b.encoder(xn.transpose(1, 2)).transpose(1, 2)              # (B, P, L): one vector per 5 steps
        seen = obs[:, :z.shape[1]]                                      # the oldest input of each position
        return recency_pool(z, b.score.weight, seen, self.log_slope.exp())

    def forward(self, x: torch.Tensor, feature: bool = False):
        """(R_s, R_d, sigma) as values (and the feature h with ``feature=True``)."""
        obs = ~torch.isnan(x)
        x0 = torch.nan_to_num(x)
        T = x.shape[1]
        m, s = _stats(x0, obs)                                           # every observed step of the window
        xn = (x0 - m) / s * obs                                          # padding becomes 0
        if self.arch == "lstm" and bool(obs.all()):
            h = self.body(xn)
        elif self.arch == "lstm":                                        # start at the first observed step
            L = obs[:, :, 0].sum(dim=1)
            idx = (torch.arange(T, device=x.device)[None, :] + (T - L)[:, None]).clamp_max(T - 1)
            packed = pack_padded_sequence(torch.gather(xn, 1, idx[:, :, None]), L.cpu(), batch_first=True,
                                          enforce_sorted=False)
            h = self.body.lstm(packed)[1][0][-1]
        else:
            t = torch.linspace(0.0, 1.0, STEPS_END + 1, device=xn.device, dtype=xn.dtype)
            h = odeint(self.body.odefunc, self.summary(xn, obs[:, :, 0]), t, method="dopri8", rtol=1e-3,
                       atol=1e-4)[-1]
        m2, s2 = m[:, :, 0], s[:, :, 0]
        a1, a2 = self.head_1(h), self.head_2(h)
        sigma = (F.softplus(a2) + SIGMA_MIN) * s2
        if self.floor:
            sigma = torch.sqrt(torch.exp(2.0 * self.log_floor) + sigma ** 2)
        out = (m2 + s2 * a1, m2 + s2 * a2, sigma)
        return (*out, h) if feature else out


def _stats(x0: torch.Tensor, obs: torch.Tensor):
    """(m_w, s_w), each (B, 1, 1): mean and standard deviation (1/n) of the observed steps of x0 (B, T, 1), whose
    padding is 0 and marked False in obs."""
    n = obs.sum(dim=1, keepdim=True).to(x0.dtype)
    m = (x0 * obs).sum(dim=1, keepdim=True) / n
    s = torch.sqrt((((x0 - m) * obs) ** 2).sum(dim=1, keepdim=True) / n) + EPS_SD
    return m, s


def window_stats(x: torch.Tensor):
    """(m_w, s_w), each (B, 1), of windows x (B, T, 1) left-padded with NaN: the mean and standard deviation of all
    their observed steps (the units the students work in)."""
    m, s = _stats(torch.nan_to_num(x), ~torch.isnan(x))
    return m[:, :, 0], s[:, :, 0]


class TakamotoStudent(nn.Module):
    """A student whose heads are read as values: ``forward(x)`` returns (R_s, R_d, sigma).

    third_head=False (TOR, Batch-KL, no teacher): R_s = m_w + s_w u_1, R_d = m_w + s_w u_2.
    third_head=True (GR-KL, with the floor): R_s = m_w + s_w u_1, its dispersion sigma_S, and R_d = m_w + s_w u_3 from
    a third linear head on the same feature (drawn after the rest of the student: same initial weights per seed).
    """

    def __init__(self, arch: str, horizon: int = HORIZON, floor: bool = False, third_head: bool = False):
        super().__init__()
        self.inner = Student(arch, horizon, floor=floor)
        self.third_head = third_head
        if third_head:
            h1 = self.inner.head_1
            self.head_3 = nn.Linear(h1.in_features, h1.out_features)

    def forward(self, x: torch.Tensor):
        """(R_s, R_d, sigma), each (B, H), for windows x (B, T, 1), T <= 60, left-padded with NaN."""
        if not self.third_head:
            return self.inner(x)
        rs, _, sigma, h = self.inner(x, feature=True)
        m, s = window_stats(x)
        return rs, m + s * self.head_3(h), sigma


def make_student(arch: str, loss: str, horizon: int = HORIZON) -> TakamotoStudent:
    """The student a loss trains: GR-KL adds the dispersion floor and the third head; every other loss uses the
    plain student."""
    grkl = loss.startswith("grkl")
    return TakamotoStudent(arch, horizon, floor=grkl, third_head=grkl)


def predict_point(model: nn.Module, x: torch.Tensor, loss: str) -> torch.Tensor:
    """The forecast: (R_s + R_d) / 2 for every loss with a teacher; R_s without a teacher (huber, mse)."""
    rs, rd, _ = model(x)
    return rs if loss in ("huber", "mse") else 0.5 * (rs + rd)


def count_params(model: nn.Module) -> int:
    """Number of parameters."""
    return sum(p.numel() for p in model.parameters())


__all__ = ["Student", "TakamotoStudent", "make_student", "predict_point", "count_params", "window_stats", "ARCHS"]
