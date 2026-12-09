"""Paths and the fixed design of the experiments.

Every path is relative to the repository root and can be moved with an environment variable:

    DISTLOSS_DATA       downloaded and processed data            (default: <root>/data)
    DISTLOSS_CACHE      corpora, teacher labels, splits, fits    (default: <root>/cache)
    DISTLOSS_OUTPUTS    trained students, logs and metrics       (default: <root>/outputs)

This module imports nothing heavy (no torch).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


DATA_DIR = _env_path("DISTLOSS_DATA", ROOT / "data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = _env_path("DISTLOSS_CACHE", ROOT / "cache")
OUTPUTS_DIR = _env_path("DISTLOSS_OUTPUTS", ROOT / "outputs")

# ── design (identical for every experiment) ──────────────────────────────────────────────────────────────────────
HORIZON = 7                      # H: forecast steps
CONTEXT = 60                     # longest history a window holds (left-padded with NaN)
MIN_CONTEXT = 30                 # shortest history; also the window of s_w in the GR-KL calibration
BATCH_SIZE = 128                 # training batch; also B of the TOR threshold
CLIP_NORM = 1.0
EPOCHS = 300                     # long protocol: no early stopping, the best validation epoch is kept
MILESTONES = (20, 50, 100, 200, 300)   # a checkpoint (best epoch so far) is written at each of these epochs
SPLIT_SEED = 42                  # window sampling, train/validation splits, leave-one-type-out pools

#: model seeds: each fixes the initial weights and the batch order of a student. The runs of the article used 42-51
#: (ten seeds; five, 42-46, for leave-one-type-out). The defaults add more seeds and include those.
SEEDS = list(range(42, 62))      # 20 seeds
SEEDS_LOO = list(range(42, 52))  # 10 seeds
ARTICLE_SEEDS = list(range(42, 52))
ARTICLE_SEEDS_LOO = list(range(42, 47))

#: the five healthcare datasets (data/processed/evaluation/<dataset>/), in the order of every output
DATASETS = ["covid", "heart_rate", "ari", "births", "emergency"]
#: count datasets: forecasts are clipped at 0
COUNT_DATASETS = {"covid", "ari", "births", "emergency"}
#: the series types of the type-matched corpus (one per evaluation dataset)
KINDS = DATASETS

#: the teacher of every experiment
TEACHER = "chronos2"
