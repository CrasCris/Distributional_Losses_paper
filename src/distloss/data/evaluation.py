"""The evaluation series and the evaluation protocol: windows, the persistence forecast and the metrics.

A forecast origin is evaluated when the 30 steps before it and the 7 after it are observed; its window holds all
the observed history before the origin, up to 60 steps (left-padded with NaN). Windows are taken with stride 1.
Metrics of a series: MAE, MSE and sMAPE (in %, 0 where truth and forecast are both 0) over all its windows and
steps; forecasts of count datasets are clipped at 0.
"""

import torch  # noqa: F401  (before numpy: see distloss/__init__.py)

import numpy as np
import pandas as pd

from distloss.config import CONTEXT, COUNT_DATASETS, DATASETS, HORIZON, MIN_CONTEXT, PROCESSED_DIR
from distloss.data.prepare import COVID_UNITS

EVAL_DIR = PROCESSED_DIR / "evaluation"
W = MIN_CONTEXT
MIN_LEN = W + 7 + 1


def load_datasets(root=EVAL_DIR) -> dict:
    """{dataset: {unit: values}} in the order of the evaluation (COVID-19 in its fixed unit order, the others by
    file name)."""
    D = {}
    for ds in DATASETS:
        folder = root / ds
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder} not found: run `python -m distloss data download` and `data prepare`")
        units = list(COVID_UNITS) if ds == "covid" else sorted(p.stem for p in folder.glob("*.csv"))
        D[ds] = {}
        for u in units:
            v = pd.read_csv(folder / f"{u}.csv").value.to_numpy(dtype=float)
            if ds == "heart_rate":
                v = v[~np.isnan(v)]
                if len(v) < MIN_LEN:
                    continue
            D[ds][u] = v
    return D


def windows(v: np.ndarray, h: int = HORIZON):
    """X (N, 30), Y (N, h), valid (N,): every origin of a series, valid when its 30 + h points are observed."""
    n = len(v) - W - h + 1
    idx = np.arange(n)[:, None]
    X = v[idx + np.arange(W)]
    Y = v[idx + W + np.arange(h)]
    valid = ~(np.isnan(X).any(1) | np.isnan(Y).any(1))
    return X, Y, valid


def history(v: np.ndarray) -> np.ndarray:
    """run[t]: number of consecutive observed points ending at t."""
    good = ~np.isnan(v)
    run = np.zeros(len(v), dtype=int)
    for t in range(len(v)):
        if good[t]:
            run[t] = run[t - 1] + 1 if t > 0 and good[t - 1] else 1
    return run


def long_windows(v: np.ndarray, h: int = HORIZON):
    """X (N, 60) left-padded with NaN, Y (N, h), valid (N,): the windows of ``windows`` with all their history."""
    _, Y, valid = windows(v, h)
    run = history(v)
    X = np.full((len(Y), CONTEXT), np.nan, dtype=np.float32)
    for i in np.flatnonzero(valid):
        e = i + W
        L = min(CONTEXT, run[e - 1])
        X[i, CONTEXT - L:] = v[e - L:e]
    return X, Y, valid


def blocks(h: int = HORIZON, D: dict | None = None) -> list:
    """[(dataset, unit, X, Y)]: the valid windows of every evaluation series, in the evaluation order."""
    D = load_datasets() if D is None else D
    out = []
    for ds in DATASETS:
        for unit, v in D[ds].items():
            X, Y, valid = long_windows(v, h)
            out.append((ds, unit, X[valid], Y[valid]))
    return out


def metrics(Y: np.ndarray, P: np.ndarray) -> dict:
    """n (windows), MAE, MSE and sMAPE of the forecasts P of one series."""
    e = np.abs(Y - P)
    den = np.abs(Y) + np.abs(P)
    return dict(n=len(Y), mae=e.mean(), mse=((Y - P) ** 2).mean(),
                smape=200.0 * np.where(den > 0, e / np.where(den > 0, den, 1.0), 0.0).mean())


def clip(ds: str, P: np.ndarray) -> np.ndarray:
    """Forecasts of a count dataset clipped at 0; others unchanged."""
    return np.maximum(P, 0.0) if ds in COUNT_DATASETS else P


def persistence(blk: list) -> pd.DataFrame:
    """Per series, the metrics of persistence (the last observed value repeated at every step)."""
    return pd.DataFrame([dict(dataset=ds, unit=u, **metrics(Y, np.repeat(X[:, -1:].astype(np.float64), Y.shape[1], 1)))
                         for ds, u, X, Y in blk])
