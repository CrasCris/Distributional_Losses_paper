"""Seeding, the shared training queue and small I/O helpers."""

import contextlib
import os
import random
import time
from pathlib import Path

# cuBLAS picks reduction orders at run time unless its workspace is fixed; must be set before CUDA initialises.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: I001  (torch before numpy: see distloss/__init__.py)

import numpy as np
import pandas as pd

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    """Reset every random generator that influences the training of one model.

    Called at the start of each model, so that all the conditions of a (student, seed) start from identical
    weights. On GPU it also forces deterministic kernels (cuDNN RNNs and some backward passes otherwise
    accumulate with atomics).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def loader_generator(seed: int) -> torch.Generator:
    """Seeded generator for ``DataLoader(shuffle=True)``: the batch order depends on the seed alone."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def to_tensor(a) -> torch.Tensor:
    """numpy array -> contiguous float32 tensor."""
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


@contextlib.contextmanager
def claim(path: Path):
    """Queue shared by several training processes.

    Yields True to the process that has to produce ``path``, False if it exists or another process holds its
    lock (an atomic ``O_EXCL`` file next to it, removed when the block ends). After a crash, delete stale
    ``*.lock`` files with no training process running.
    """
    path = Path(path)
    if path.exists():
        yield False
        return
    lock = Path(str(path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        yield False
        return
    os.close(fd)
    try:
        yield True
    finally:
        lock.unlink(missing_ok=True)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV atomically (a temporary file, then a replace; retried while Windows holds the file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    for _ in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1)
    os.replace(tmp, path)


def append_csv(row: dict, path: Path) -> None:
    """Append one row to a CSV, writing the header if the file is new."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def save_atomic(obj, path: Path) -> None:
    """``torch.save`` through a temporary file, so an interrupted write never leaves a broken file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
