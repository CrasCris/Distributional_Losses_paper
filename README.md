# Distributional_Losses_paper

Code of the experiments of the article on distributional distillation losses for small forecasting students
(Diaz-Garces, Ríos-Gutiérrez, Romo-Bucheli). Chronos-2 is distilled into an LSTM and a Neural ODE of about 1,000
parameters with seven losses (TOR; Batch-KL and the gated residual KL, GR-KL, each with a Gaussian, a Laplace and a
Johnson SU family) on windows of up to 60 steps and a horizon of seven steps, and the students are evaluated on five
healthcare datasets (COVID-19, heart rate, acute respiratory infections, births, emergency visits).

Every student is trained and forecasts **as in Takamoto et al. (2020)**: the heads predict the value itself
(R = m_w + s_w u, with m_w, s_w the mean and standard deviation of the whole observed window and no skip connection
from the last observed value), the forecast is the mean of the two heads,
(R_s + R_d) / 2, R_d imitates the teacher with Takamoto's L_D, and TOR uses a single outlier threshold. The details,
the conditions and the names are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

The repository contains the code to download the data, build the corpora, label them with the teacher, train every
student and score them. It contains no data, no trained weights and no code for tables, reports or figures.

## Install

```sh
conda env create -f environment.yml
conda activate distloss
# for a CUDA GPU (recommended):
pip install --force-reinstall torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
```

Python 3.11, PyTorch 2.7.1 and the other versions pinned in `environment.yml` are those the experiments were run with
(Windows 11). Linux works the same way. `environment.yml` installs this package in editable mode (`pip install -e .`).

## Running the experiments

```sh
# 1. data (docs/DATA.md): ~3 GB; the DANE births microdata need a manual download first
python -m distloss data download
python -m distloss data prepare

# 2. corpora and teacher labels -> cache/
python -m distloss corpus general matched          # windows of both corpora (seed 42)
python -m distloss label all                       # Chronos-2 labels (GPU recommended)
python -m distloss corpus series_split loo         # split by series; corpora without one type (labels their new windows)
python -m distloss calibrate                       # GR-KL calibration of the teacher (Gaussian, Laplace, Johnson SU)

# 3. training -> outputs/runs/   (resumable; several processes can share the queue)
python -m distloss train --student lstm                                   # on the GPU
python -m distloss train --student ode --device cpu --threads 1           # in several CPU processes
#    or both at once, 3 LSTM + 6 ODE processes as in the article:
bash scripts/train_parallel.sh

# 4. scoring on the five healthcare datasets -> outputs/evaluation/
python -m distloss evaluate
```

`python -m distloss run-all` runs every step in one process, and `python -m distloss smoke-test` runs the chain on a
small sample (Chronos-2 labels of 512 windows, the three GR-KL calibrations and two epochs of every loss).

### Seeds

By default every condition is trained with **20 seeds (42-61)** and the leave-one-type-out conditions with **10
(42-51)**: twice the seeds of the article (42-51 and 42-46), which are included. `--article-seeds` trains only the
seeds of the article; `--seeds`, `--conditions` and `--losses` select any part of the grid (920 runs by default, 460
with the article's seeds). The seeds are listed in `src/distloss/config.py` and [docs/SEEDS.md](docs/SEEDS.md).

### Outputs

| path | content |
|---|---|
| `cache/corpora/`, `cache/labels/` | the windows of both corpora and their Chronos-2 labels (centre and dispersion) |
| `cache/splits/` | `matched_series`, `general_series` and `loo_<type>`: training/validation by series, with labels |
| `cache/fits/` | the GR-KL calibration of the teacher on each split and family |
| `outputs/runs/<condition>/<student>_<loss>_s<seed>_e<epoch>.pth` | the best epoch among the first `<epoch>` (`e300`: the final student); `curves/` per-epoch losses; `state/` resumable state |
| `outputs/runs/train_log.csv`, `failures.csv` | one row per finished run (parameters, best epoch, minutes); failed runs |
| `outputs/evaluation/metrics_per_series.csv` | MAE, MSE and sMAPE of every checkpoint on each evaluation series |
| `outputs/evaluation/metrics_per_run.csv` | per checkpoint: MAE, RMSE and sMAPE relative to persistence on each dataset and their mean over the five datasets (`mae_mean5`, the metric of the article), over four (without births) and their median |

Paths can be moved with the environment variables `DISTLOSS_DATA`, `DISTLOSS_CACHE` and `DISTLOSS_OUTPUTS`.

## Repository layout

```
src/distloss/
  models.py        the students (LSTM and Neural ODE) with value heads as in Takamoto et al. (2020)
  losses.py        TOR (single threshold), Batch-KL and GR-KL (three families each), Takamoto's L_D, controls
  calibration.py   GR-KL: the teacher's and persistence's residual distributions and the gate
  training.py      the long training protocol (300 epochs, cosine, best validation epoch)
  teachers.py      Chronos-2 labelling
  experiments.py   the conditions, the calibration of every split and the training queue
  evaluation.py    scoring on the five healthcare datasets, relative to persistence
  pipeline.py      run-all and smoke-test
  data/            sources (URLs, SHA-256, licenses), download, preparation, corpora, evaluation windows
scripts/train_parallel.sh   several training processes sharing the queue
docs/              DATA.md, EXPERIMENTS.md, SEEDS.md
```

## Citation and license

Code: MIT ([LICENSE](LICENSE)). The data keep their own licenses: see [docs/DATA.md](docs/DATA.md). If you use this
code, please cite the article (see `CITATION.cff`).

Takamoto, M., Morishita, Y., & Imaoka, H. (2020). An efficient method of training small models for regression
problems with knowledge distillation. arXiv:2002.12597.
