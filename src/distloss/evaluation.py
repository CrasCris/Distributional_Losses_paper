"""Scoring of the trained students on the five healthcare datasets.

    python -m distloss evaluate [--conditions ...] [--epochs 300] [--device cuda|cpu]

Every checkpoint is scored on all the evaluation windows (``distloss.data.evaluation``: up to 60 steps of history,
7 steps ahead, stride 1), with the forecast of its loss (``models.predict_point``) and count datasets clipped at 0.
The windows are concatenated in the evaluation order and forecast in batches of 2048, as in the article (the batch
matters for the last digits: the adaptive ODE solver chooses its steps for the whole batch).

Outputs (outputs/evaluation/):

    persistence_per_series.csv   MAE, MSE and sMAPE of persistence per series
    scores/<condition>/<student>_<loss>_s<seed>_e<epoch>.csv   the same per series for one checkpoint (kept: a
                                 checkpoint already scored is not scored again)
    metrics_per_series.csv       all the scores together
    metrics_per_run.csv          per checkpoint: MAE, RMSE and sMAPE relative to persistence on each dataset (the mean
                                 over its series, RMSE = square root of the MSE of each series, divided by the same
                                 mean for persistence) and their mean over the five datasets (``*_mean5``), over the
                                 four without births (``*_mean4``) and their median (``*_median5``); < 1 is better
                                 than persistence
"""

from pathlib import Path

import torch  # before numpy: see distloss/__init__.py

import numpy as np
import pandas as pd

from distloss.config import DATASETS, EPOCHS, HORIZON, OUTPUTS_DIR
from distloss.data import evaluation as ev
from distloss.models import make_student, predict_point
from distloss.utils import DEVICE, write_csv

OUT = OUTPUTS_DIR / "evaluation"
BATCH = 2048
METRICS = ("mae", "rmse", "smape")


class EvalSet:
    """The evaluation windows, kept on the device; scoring a student is one pass over them."""

    def __init__(self, device=DEVICE):
        self.blocks = ev.blocks(HORIZON)
        self.device = device
        self.Xnp = np.concatenate([b[2] for b in self.blocks])
        self.X = torch.tensor(self.Xnp[:, :, None], dtype=torch.float32, device=device)
        self.slices, k0 = [], 0
        for b in self.blocks:
            self.slices.append(slice(k0, k0 + len(b[2])))
            k0 += len(b[2])

    def predict(self, model, loss: str) -> np.ndarray:
        """Point forecasts of a student on every evaluation window (float64), in batches of 2048."""
        model.eval()
        with torch.no_grad():
            P = torch.cat([predict_point(model, self.X[j:j + BATCH], loss) for j in range(0, len(self.X), BATCH)])
        return P.cpu().numpy().astype(np.float64)

    def rows(self, P: np.ndarray, **key) -> list:
        """One row of metrics per series for the forecasts P (count datasets clipped at 0)."""
        return [dict(dataset=ds, unit=u, **key, **ev.metrics(Y, ev.clip(ds, P[s])))
                for (ds, u, X, Y), s in zip(self.blocks, self.slices, strict=True)]


def levels(d: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Per key and dataset: the mean over its series of the MAE, the RMSE (square root of each series' MSE) and the
    sMAPE."""
    return d.assign(rmse=np.sqrt(d.mse)).groupby(keys + ["dataset"])[list(METRICS)].mean().reset_index()


def relative_metrics(scores: pd.DataFrame, persistence: pd.DataFrame, keys: list) -> pd.DataFrame:
    """One row per key (a checkpoint): every metric relative to persistence on each dataset, and their mean over the
    five datasets, over the four without births and their median."""
    lv = levels(scores, keys)
    pers = levels(persistence.assign(_k=0), ["_k"]).set_index("dataset")
    for k in METRICS:
        lv[k] = lv[k] / pers.loc[lv.dataset, k].to_numpy()
    w = lv.pivot_table(index=keys, columns="dataset", values=list(METRICS))
    out = {}
    for k in METRICS:
        m = w[k][DATASETS]
        out[f"{k}_mean5"] = m.mean(1)
        out[f"{k}_mean4"] = m.drop(columns="births").mean(1)
        out[f"{k}_median5"] = m.median(1)
        for ds in DATASETS:
            out[f"{k}_{ds}"] = m[ds]
    return pd.DataFrame(out).reset_index()


def checkpoints(runs: Path, conditions: list | None, epochs: set) -> list:
    """[(condition, student, loss, seed, epoch, path)] of the checkpoints of these epochs under outputs/runs/."""
    out = []
    for cond_dir in sorted(p for p in runs.iterdir() if p.is_dir()):
        if conditions and cond_dir.name not in conditions:
            continue
        for p in sorted(cond_dir.glob("*_s*_e*.pth")):
            stem, epoch = p.stem.rsplit("_e", 1)
            name, seed = stem.rsplit("_s", 1)
            student, loss = name.split("_", 1)
            if int(epoch) in epochs and not Path(str(p) + ".lock").exists():
                out.append((cond_dir.name, student, loss, int(seed), int(epoch), p))
    return out


def main(a) -> int:
    """Entry point of the command (see the module docstring)."""
    from distloss.experiments import RUNS
    runs = Path(a.runs) if getattr(a, "runs", None) else RUNS
    device = torch.device(a.device) if a.device else DEVICE
    E = EvalSet(device)
    print(f"  {len(E.Xnp)} evaluation windows in {len(E.blocks)} series; device {device}", flush=True)
    pers = ev.persistence(E.blocks)
    write_csv(pers, OUT / "persistence_per_series.csv")
    conds = a.conditions.split(",") if a.conditions else None
    epochs = {int(e) for e in a.epochs.split(",")} if a.epochs else {EPOCHS}
    todo = checkpoints(runs, conds, epochs) if runs.exists() else []
    scored = 0
    for cond, student, loss, seed, epoch, path in todo:
        out = OUT / "scores" / cond / f"{path.stem}.csv"
        if out.exists():
            continue
        model = make_student(student, loss).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        rows = E.rows(E.predict(model, loss), condition=cond, student=student, loss=loss, seed=seed, epoch=epoch)
        write_csv(pd.DataFrame(rows), out)
        scored += 1
    files = sorted((OUT / "scores").glob("*/*.csv"))
    if files:
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        write_csv(d, OUT / "metrics_per_series.csv")
        keys = ["condition", "student", "loss", "seed", "epoch"]
        write_csv(relative_metrics(d, pers, keys), OUT / "metrics_per_run.csv")
    print(f"  {scored} checkpoints scored now, {len(files)} in total; outputs in {OUT}", flush=True)
    return 0


__all__ = ["main", "EvalSet", "relative_metrics"]
