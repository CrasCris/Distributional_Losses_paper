"""The conditions of the experiments, the GR-KL calibration fits and the training queue.

    python -m distloss calibrate                          GR-KL calibration fits -> cache/fits/
    python -m distloss train --student lstm|ode           every run of every condition (resumable, shared queue)

Conditions (every student trained and forecasting as in Takamoto et al., 2020; ``distloss.models``):

    matched               the seven losses on the type-matched corpus (split by series)
    general               the seven losses on the general corpus (Time-300B healthcare, split by series)
    no_teacher            Huber and MSE on the observed values, type-matched corpus
    general_no_teacher    Huber, general corpus
    trivial_teacher       TOR with persistence as the teacher (mu = last observed value, dispersion 0), type-matched
    loo_<type>            GR-KL (Laplace) on the type-matched corpus without one type (same number of windows)
    loo_<type>_no_teacher Huber on the same corpus

Students: ``lstm`` and ``ode`` (``distloss.models``). Seeds: ``config.SEEDS`` (``config.SEEDS_LOO`` for the
leave-one-type-out conditions); ``--article-seeds`` restricts them to the seeds of the article.

Training is resumable and several processes can share the queue (a .lock file per run): launch the same command in as
many processes as the machine holds (the article's runs: 3 LSTM processes on one GPU and 6-9 ODE processes on the CPU
with ``--device cpu --threads 1``). A run that fails is recorded in outputs/runs/failures.csv and marked with a
``.failed`` file next to its final checkpoint; the worker goes on with the next run (delete the marker to retry it).

Outputs: outputs/runs/<condition>/<student>_<loss>_s<seed>_e<epoch>.pth (the best epoch among the first <epoch>;
e300 is the final student), the per-epoch curves in outputs/runs/<condition>/curves/, the resumable state in
outputs/runs/<condition>/state/ and one row per finished run in outputs/runs/train_log.csv.
"""

import traceback
from datetime import datetime
from pathlib import Path

import torch  # noqa: F401  (before numpy: see distloss/__init__.py)

import numpy as np

from distloss.calibration import FIT_KEYS, fit_teacher
from distloss.config import (ARTICLE_SEEDS, ARTICLE_SEEDS_LOO, CACHE_DIR, EPOCHS, HORIZON, KINDS, OUTPUTS_DIR, SEEDS,
                             SEEDS_LOO)
from distloss.data.corpora import SPLITS, load
from distloss.losses import GRKL_FAMILY, NO_TEACHER, SEVEN_LOSSES

FITS = CACHE_DIR / "fits"
RUNS = OUTPUTS_DIR / "runs"
STUDENTS = ("lstm", "ode")
#: the seven losses in the order the queue takes them: the slowest first, so that no long run starts last
QUEUE_ORDER = ["batchkl_jsu", "grkl_jsu", "batchkl_laplace", "grkl_gaussian", "batchkl_gaussian", "grkl_laplace", "tor"]
assert sorted(QUEUE_ORDER) == sorted(SEVEN_LOSSES)

#: condition -> split, losses, seeds, teacher (the trivial teacher is persistence). The order is the queue's.
CONDITIONS = {
    "matched": dict(split="matched_series", losses=QUEUE_ORDER, seeds=SEEDS),
    "general": dict(split="general_series", losses=QUEUE_ORDER, seeds=SEEDS),
    "no_teacher": dict(split="matched_series", losses=["huber", "mse"], seeds=SEEDS),
    "general_no_teacher": dict(split="general_series", losses=["huber"], seeds=SEEDS),
    "trivial_teacher": dict(split="matched_series", losses=["tor"], seeds=SEEDS, teacher="persistence"),
}
CONDITIONS.update({f"loo_{k}": dict(split=f"loo_{k}", losses=["grkl_laplace"], seeds=SEEDS_LOO) for k in KINDS})
CONDITIONS.update({f"loo_{k}_no_teacher": dict(split=f"loo_{k}", losses=["huber"], seeds=SEEDS_LOO) for k in KINDS})
#: the conditions the default ``train`` command runs, in order (all of them)
DEFAULT_CONDITIONS = list(CONDITIONS)


# ── splits and calibration fits ──────────────────────────────────────────────────────────────────────────────────

def split_data(name: str) -> dict:
    """A split with its Chronos-2 labels (cache/splits/<name>.npz): matched_series, general_series, loo_<type>."""
    path = SPLITS / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m distloss corpus` and `python -m distloss label` first")
    return load(path)


def fit_path(split: str, family: str) -> Path:
    """cache/fits/<split>_<family>.npz."""
    return FITS / f"{split}_{family}.npz"


#: the fits the conditions need: the three families on both corpora, the Laplace on the leave-one-type-out corpora
FITS_NEEDED = ([(s, f) for s in ("matched_series", "general_series") for f in ("normal", "laplace", "jsu")]
               + [(f"loo_{k}", "laplace") for k in KINDS])


def calibrate_all(args=None) -> None:
    """Fit and save the GR-KL calibration of every split the conditions need (existing fits are kept unless
    ``--force``)."""
    force = bool(getattr(args, "force", False))
    for split, fam in FITS_NEEDED:
        out = fit_path(split, fam)
        if out.exists() and not force:
            print(f"  {split} {fam}: already there")
            continue
        try:
            z = split_data(split)
        except FileNotFoundError as e:
            print(f"  [skip] {split}: {e}")
            continue
        fit = fit_teacher(z, fam)
        FITS.mkdir(parents=True, exist_ok=True)
        np.savez(out, **{k: fit[k] for k in FIT_KEYS})
        print(f"  {split} {fam}: gate mean {fit['g_tr'].mean():.2f} (train) / {fit['g_va'].mean():.2f} (validation)",
              flush=True)


def load_fit(split: str, loss: str) -> dict | None:
    """The calibration fit a GR-KL loss uses on a split (None for other losses)."""
    if loss not in GRKL_FAMILY:
        return None
    path = fit_path(split, GRKL_FAMILY[loss])
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m distloss calibrate` first")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def trivial_teacher(z: dict) -> dict:
    """The labels of a teacher that repeats the last observed value of each window, with dispersion 0."""
    z = dict(z)
    for side in ("tr", "va"):
        z[f"mu_{side}"] = np.repeat(z[f"X_{side}"][:, -1:].astype(np.float32), HORIZON, axis=1)
        z[f"d_{side}"] = np.zeros_like(z[f"mu_{side}"])
    return z


def truncate(z: dict, fit: dict | None, n: int | None):
    """Smoke tests: the first n training and n // 4 validation windows."""
    if not n:
        return z, fit
    cut = lambda d: {k: (v[:n] if k.endswith("_tr") else v[:max(n // 4, 1)] if k.endswith("_va") else v)  # noqa: E731
                     for k, v in d.items()}
    return cut(z), (cut(fit) if fit is not None else None)


# ── the run grid and the queue ───────────────────────────────────────────────────────────────────────────────────

def _sel(default: list, option: str | None, conv=str) -> list:
    return [conv(v) for v in option.split(",")] if option else default


def seeds_of(cond: str, a) -> list:
    """The seeds of a condition: --seeds, else the article's with --article-seeds, else the defaults."""
    loo = cond.startswith("loo_")
    if getattr(a, "seeds", None):
        return _sel([], a.seeds, int)
    if getattr(a, "article_seeds", False):
        return ARTICLE_SEEDS_LOO if loo else ARTICLE_SEEDS
    return CONDITIONS[cond]["seeds"]


def grid(a) -> list:
    """[(condition, split, loss, seed, teacher)] in the order of the queue (condition, then seed, then loss)."""
    out = []
    for cond in _sel(DEFAULT_CONDITIONS, getattr(a, "conditions", None)):
        if cond not in CONDITIONS:
            raise SystemExit(f"unknown condition {cond!r} (one of {', '.join(CONDITIONS)})")
        c = CONDITIONS[cond]
        losses = [l for l in c["losses"] if not getattr(a, "losses", None) or l in a.losses.split(",")]
        for seed in seeds_of(cond, a):
            for loss in losses:
                out.append((cond, c["split"], loss, seed, c.get("teacher", "chronos2")))
    return out


def run_name(student: str, loss: str, seed: int) -> str:
    return f"{student}_{loss}_s{seed}"


def checkpoint_path(out: Path, cond: str, name: str, epoch: int) -> Path:
    return out / cond / f"{name}_e{epoch}.pth"


def train(a) -> None:
    """Train every run of one student that has no final checkpoint yet (shared queue)."""
    from distloss.training import teacher_inputs, train as train_run
    from distloss.utils import DEVICE, append_csv, claim

    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device) if a.device else DEVICE
    out = Path(a.out) if a.out else RUNS
    epochs = a.epochs or EPOCHS
    runs = grid(a)
    print(f"  {a.student}: {len(runs)} runs in the grid; {epochs} epochs; device {device}", flush=True)
    cache = {}
    for cond, split, loss, seed, teacher in runs:
        name = run_name(a.student, loss, seed)
        final = checkpoint_path(out, cond, name, epochs)
        failed = Path(str(final) + ".failed")
        if failed.exists():
            continue
        with claim(final) as mine:
            if not mine:
                continue
            # missing data stop the worker (nothing is marked as failed)
            if split not in cache:
                cache[split] = split_data(split)
            z = cache[split] if teacher == "chronos2" else trivial_teacher(cache[split])
            z, fit = truncate(z, load_fit(split, loss), a.max_train)
            try:
                inp = teacher_inputs(loss, z, fit)
                print(f"\n  [{cond}/{name}] {len(z['y_tr'])} training / {len(z['y_va'])} validation windows", flush=True)
                row = train_run(a.student, loss, seed, z, inp,
                                lambda e, _c=cond, _n=name: checkpoint_path(out, _c, _n, e),
                                out / cond / "state" / f"{name}.pt", curve_csv=out / cond / "curves" / f"{name}.csv",
                                epochs=epochs, device=device)
                row.update(condition=cond, split=split, teacher="none" if loss in NO_TEACHER else teacher)
                append_csv(row, out / "train_log.csv")
                print(f"  [{cond}/{name}] done: best epoch {row['best_epoch']} of {epochs}, "
                      f"validation loss {row['best_val_loss']:.4f}, {row['minutes']:.0f} min", flush=True)
            except Exception as e:                      # recorded; the worker goes on with the next run
                append_csv(dict(condition=cond, run=name, error=f"{type(e).__name__}: {e}",
                                timestamp=datetime.now().isoformat(timespec="seconds")), out / "failures.csv")
                traceback.print_exc()
                failed.parent.mkdir(parents=True, exist_ok=True)
                failed.touch()
    print(f"\n  all {a.student} runs of the grid are finished or taken by another process", flush=True)


__all__ = ["CONDITIONS", "STUDENTS", "FITS_NEEDED", "calibrate_all", "train", "grid", "split_data", "load_fit",
           "trivial_teacher", "run_name", "checkpoint_path"]
