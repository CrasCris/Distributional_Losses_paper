"""Training of one student (the long protocol of the article).

300 epochs without early stopping; Adam with a cosine learning rate (peak 3e-3 after 5 warm-up epochs, decaying to 1 %
of the peak at the last epoch); batches of 128 windows, gradient clipping at norm 1.0, non-finite batches skipped and
counted. After every epoch the loss of the run is computed on the validation windows (batches of 128 in a fixed order,
the mean of the finite ones); the final student is the epoch with the lowest validation loss. At every milestone E the
best checkpoint among the first E epochs is written (the one at 300 is the final student). Resumable: the full state
(weights, optimiser, batch order, best epoch) is saved after every epoch.

The seed fixes the initial weights and the batch order (``seed_everything`` before the model is built, a seeded
generator for the shuffle), so all the losses and conditions of a (student, seed) start from the same weights and see
the batches in the same order.
"""

import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import torch  # before numpy: see distloss/__init__.py
import torch.nn as nn

import numpy as np
import pandas as pd

from distloss.config import BATCH_SIZE, CLIP_NORM, EPOCHS, MILESTONES
from distloss.losses import GRKL_FAMILY, NO_TEACHER, JSUShape, batch_loss, residual_shape, tor_threshold_pooled
from distloss.models import count_params, make_student, predict_point
from distloss.utils import DEVICE, loader_generator, save_atomic, seed_everything, to_tensor, write_csv

LR = 1e-3                         # Adam's initial value (replaced by the schedule before the first step)
COSINE_PEAK, WARMUP, LR_FLOOR = 3e-3, 5, 0.01


@dataclass
class TeacherInputs:
    """What a loss receives besides the observed values: on the training and the validation windows, the
    teacher's centre mu, its calibrated scale s and the gate w (GR-KL); the TOR threshold; the Johnson SU shape (GR-KL
    with that family). Losses that do not use a term receive ones."""

    mu_tr: torch.Tensor
    s_tr: torch.Tensor
    w_tr: torch.Tensor
    mu_va: torch.Tensor
    s_va: torch.Tensor
    w_va: torch.Tensor
    eps: torch.Tensor
    shape: JSUShape | None = field(default=None)


def teacher_inputs(loss: str, split: dict, fit: dict | None = None) -> TeacherInputs:
    """The inputs of ``loss`` on a split (arrays X_tr, y_tr, mu_tr, X_va, y_va, mu_va).

    GR-KL takes the centre, scale and gate of its calibration ``fit`` (``distloss.calibration``); TOR and Batch-KL take
    the teacher's centre (TOR also its single threshold, Eq. 3 on the training residuals of every step pooled); the
    controls without a teacher take the observed values.
    """
    y_tr, y_va = split["y_tr"], split["y_va"]
    H = y_tr.shape[1]
    if loss in NO_TEACHER:
        a, b = to_tensor(y_tr), to_tensor(y_va)
        return TeacherInputs(a, torch.ones_like(a), torch.ones_like(a), b, torch.ones_like(b), torch.ones_like(b),
                             torch.full((H,), float("inf")))
    if loss in GRKL_FAMILY:
        if fit is None:
            raise ValueError(f"{loss} needs its calibration fit")
        t = {k: to_tensor(fit[k]) for k in ("mu_tr", "s_tr", "g_tr", "mu_va", "s_va", "g_va")}
        shape = residual_shape(fit["th"]) if GRKL_FAMILY[loss] == "jsu" else None
        return TeacherInputs(t["mu_tr"], t["s_tr"], t["g_tr"], t["mu_va"], t["s_va"], t["g_va"], torch.zeros(H), shape)
    mu_tr, mu_va = to_tensor(split["mu_tr"]), to_tensor(split["mu_va"])
    eps = torch.tensor(tor_threshold_pooled(y_tr, mu_tr.numpy()), dtype=torch.float32)
    return TeacherInputs(mu_tr, torch.ones_like(mu_tr), torch.ones_like(mu_tr), mu_va, torch.ones_like(mu_va),
                         torch.ones_like(mu_va), eps)


def learning_rate(epoch: int, epochs: int) -> float:
    """Learning rate of epoch ``epoch`` (1-based) of a run of ``epochs`` epochs: linear warm-up, then cosine."""
    if epoch <= WARMUP:
        return COSINE_PEAK * epoch / WARMUP
    t = (epoch - WARMUP) / max(epochs - WARMUP, 1)
    return COSINE_PEAK * (LR_FLOOR + (1 - LR_FLOOR) * 0.5 * (1 + math.cos(math.pi * t)))


class _Run:
    """The seeded model, loader, validation tensors and optimiser of one run."""

    def __init__(self, arch: str, loss: str, seed: int, split: dict, inputs: TeacherInputs, device=DEVICE):
        self.loss, self.device, self.inputs = loss, device, inputs
        seed_everything(seed)
        self.model = make_student(arch, loss, split["y_tr"].shape[1]).to(device)
        self.gen = loader_generator(seed)
        self.loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(to_tensor(split["X_tr"][:, :, None]), to_tensor(split["y_tr"]),
                                           inputs.mu_tr, inputs.s_tr, inputs.w_tr),
            batch_size=BATCH_SIZE, shuffle=True, generator=self.gen)
        self.Xv = to_tensor(split["X_va"][:, :, None]).to(device)
        self.yv = to_tensor(split["y_va"]).to(device)
        self.va = tuple(a.to(device) for a in (inputs.mu_va, inputs.s_va, inputs.w_va))
        self.eps = inputs.eps.to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=LR)

    def fn(self, out, y, mu, s, w):
        """The loss of one batch."""
        return batch_loss(self.loss, out, y, mu, s, w, self.eps, self.inputs.shape)

    def epoch(self) -> tuple[float, int, int]:
        """One pass over the training batches: (mean loss of the finite batches, finite batches, skipped)."""
        self.model.train()
        tot, nb, skipped = 0.0, 0, 0
        for Xb, yb, mub, sb, wb in self.loader:
            Xb, yb, mub, sb, wb = (a.to(self.device) for a in (Xb, yb, mub, sb, wb))
            self.opt.zero_grad()
            L = self.fn(self.model(Xb), yb, mub, sb, wb)
            if not torch.isfinite(L):
                skipped += 1
                continue
            L.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), CLIP_NORM)
            self.opt.step()
            tot += float(L.detach())
            nb += 1
        return tot / max(nb, 1), nb, skipped

    def validate(self) -> tuple[list, torch.Tensor]:
        """Validation loss of every batch of 128 (in order) and the point forecasts."""
        self.model.eval()
        B, mv, sv, wv = BATCH_SIZE, *self.va
        with torch.no_grad():
            vl = [float(self.fn(self.model(self.Xv[i:i + B]), self.yv[i:i + B], mv[i:i + B], sv[i:i + B], wv[i:i + B]))
                  for i in range(0, len(self.Xv), B)]
            pv = torch.cat([predict_point(self.model, self.Xv[i:i + B], self.loss) for i in range(0, len(self.Xv), B)])
        return vl, pv


def train(arch: str, loss: str, seed: int, split: dict, inputs: TeacherInputs, checkpoint: callable, state_path: Path,
          curve_csv: Path | None = None, epochs: int = EPOCHS, milestones: tuple = MILESTONES, device=DEVICE,
          verbose: bool = True) -> dict:
    """Train one student. ``checkpoint(E)`` is the path of the best checkpoint among the first E epochs, written at
    every milestone E <= epochs and at the last epoch. Resumes from ``state_path`` if it exists. Returns the log row."""
    r = _Run(arch, loss, seed, split, inputs, device)
    marks = sorted({m for m in milestones if m <= epochs} | {epochs})
    st = dict(ep=0, best=float("inf"), best_ep=0, best_state=None, nonfinite=0, nan_epochs=0, secs=0.0)
    state_path = Path(state_path)
    if state_path.exists():
        s = torch.load(state_path, map_location="cpu", weights_only=False)
        r.model.load_state_dict(s.pop("model"))
        r.opt.load_state_dict(s.pop("opt"))
        r.gen.set_state(s.pop("gen"))
        torch.set_rng_state(s.pop("rng"))
        st.update(s)
        if verbose:
            print(f"  [{state_path.stem}] resumed after epoch {st['ep']}", flush=True)
    rows = []
    if curve_csv is not None and Path(curve_csv).exists():
        rows = pd.read_csv(curve_csv).query(f"epoch <= {st['ep']}").to_dict("records")
    t0 = time.perf_counter() - st["secs"]
    for ep in range(st["ep"] + 1, epochs + 1):
        for g in r.opt.param_groups:
            g["lr"] = learning_rate(ep, epochs)
        train_loss, _, sk = r.epoch()
        st["nonfinite"] += sk
        vl, pv = r.validate()
        fin = [v for v in vl if np.isfinite(v)]
        val = float(np.mean(fin)) if fin else float("nan")
        if not np.isfinite(val):
            st["nan_epochs"] += 1
        if np.isfinite(val) and val < st["best"] - 1e-9:
            st.update(best=val, best_ep=ep, best_state={k: v.detach().clone() for k, v in r.model.state_dict().items()})
        if ep in marks:
            save_atomic(st["best_state"] if st["best_state"] is not None else r.model.state_dict(), checkpoint(ep))
        st["secs"] = time.perf_counter() - t0
        rows.append(dict(epoch=ep, lr=r.opt.param_groups[0]["lr"], train_loss=train_loss, val_loss=val,
                         val_mae=float((pv - r.yv).abs().mean()), val_rmse=float(((pv - r.yv) ** 2).mean().sqrt()),
                         best_epoch=st["best_ep"], best_val_loss=st["best"], secs=round(st["secs"], 1)))
        if curve_csv is not None:
            write_csv(pd.DataFrame(rows), curve_csv)
        st["ep"] = ep
        save_atomic(dict(model=r.model.state_dict(), opt=r.opt.state_dict(), gen=r.gen.get_state(),
                         rng=torch.get_rng_state(), **st), state_path)
        if verbose and (ep % 10 == 0 or ep == 1):
            print(f"    [{state_path.stem}] epoch {ep}/{epochs} train {train_loss:.4f} val {val:.4f} "
                  f"(best {st['best_ep']})  ({st['secs']:.0f}s)", flush=True)
    row = dict(student=arch, loss=loss, seed=seed, params=count_params(r.model), epochs=epochs, best_epoch=st["best_ep"],
               best_val_loss=st["best"], nonfinite_batches=st["nonfinite"], nan_epochs=st["nan_epochs"],
               minutes=round(st["secs"] / 60, 1), timestamp=datetime.now().isoformat(timespec="seconds"))
    return row


__all__ = ["TeacherInputs", "teacher_inputs", "learning_rate", "train"]
