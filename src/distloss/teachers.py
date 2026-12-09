"""The teacher: Chronos-2 (amazon/chronos-2), zero-shot, on windows of up to 60 steps.

Each window is z-normalised with its own mean and standard deviation before entering the model, and its 21
quantiles are returned to the original scale; the centre is the median (q0.50) and the native dispersion
(q0.75 - q0.25) / 1.349. Windows are grouped by context length (one call per length), as when the labels of the
article were made. Command: ``python -m distloss label``.
"""

import time

import torch  # before numpy: see distloss/__init__.py

import numpy as np

from distloss.config import CONTEXT, HORIZON, SPLIT_SEED
from distloss.utils import DEVICE

CHRONOS2 = "amazon/chronos-2"


def load_chronos2(device=None):
    """The Chronos-2 pipeline (weights from the Hugging Face Hub, ~0.5 GB the first time)."""
    import os
    # transformers imports TensorFlow when it is installed (not needed here; in some environments it crashes torch)
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    from chronos import Chronos2Pipeline
    torch.manual_seed(SPLIT_SEED)
    dev = str(device or DEVICE)
    return Chronos2Pipeline.from_pretrained(CHRONOS2, device_map="cuda" if dev.startswith("cuda") else "cpu")


def _znorm(t):
    m = t.mean(-1, keepdim=True)
    s = t.std(-1, keepdim=True).clamp(min=1e-6)
    return (t - m) / s, m, s


def chronos2_quantiles(model, X: np.ndarray, h: int = HORIZON, batch: int = 256) -> np.ndarray:
    """(N, 21, h) quantiles in data units for windows X (N, L) of one length."""
    outs = []
    for i in range(0, len(X), batch):
        t = torch.from_numpy(X[i:i + batch]).float()
        n, m, s = _znorm(t)
        out = model.predict(n.unsqueeze(1), prediction_length=h)
        q = torch.stack([o[0] for o in out], 0)
        outs.append((q * s.unsqueeze(-1) + m.unsqueeze(-1)).float().numpy())
    return np.concatenate(outs, 0)


def label_windows(model, X: np.ndarray, h: int = HORIZON, verbose: bool = True):
    """(mu, d), each (N, h) float32, for windows X (N, 60) left-padded with NaN."""
    L = (~np.isnan(X)).sum(axis=1)
    mu = np.empty((len(X), h), dtype=np.float32)
    d = np.empty_like(mu)
    t0, done, told = time.perf_counter(), 0, 0
    for length in np.unique(L):
        rows = np.flatnonzero(L == length)
        q = torch.from_numpy(chronos2_quantiles(model, np.ascontiguousarray(X[rows, CONTEXT - length:],
                                                                             dtype=np.float32), h, 256))
        mu[rows], d[rows] = q[:, 10, :].numpy(), ((q[:, 15, :] - q[:, 5, :]) / 1.349).numpy()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        done += len(rows)
        if verbose and done - told >= 2000:
            told = done
            print(f"    Chronos-2: {done}/{len(X)} windows  ({time.perf_counter() - t0:.0f}s)", flush=True)
    return mu, d


def main(args) -> None:
    """Entry point of the command (see the module docstring)."""
    from distloss.data import corpora
    corpora.label(args)
