# Experiments

Chronos-2 is distilled into two students of about 1,000 parameters (an LSTM and a Neural ODE) with seven losses
(TOR, Batch-KL and GR-KL, the last two with a Gaussian, a Laplace and a Johnson SU family), on two distillation
corpora, and the students are evaluated on five healthcare datasets. Every student is **trained and forecasts as in
Takamoto et al. (2020)**.

## Students and forecast (as in Takamoto et al., 2020)

| | |
|---|---|
| normalisation | the window is expressed in units of m_w, s_w, the mean and standard deviation of **all its observed steps** (30 to 60), with no affine parameters and no asinh (RevIN without its affine part). The teacher uses the same statistics: Chronos-2 gets each window z-normalised with its own mean and standard deviation, and the GR-KL calibration takes the same s_w as its scale covariate. The runs of the article used the last 30 steps and passed the older ones through asinh; see below |
| heads | read as values: R = m_w + s_w u. There is **no skip connection from the last observed value**: persistence is not built into the forecast |
| forecast, losses with a teacher | (R_s + R_d) / 2, the mean of the two heads |
| forecast, controls without a teacher | R_s (there is no R_d to train) |
| R_s | trained by the loss of each row (unchanged) |
| R_d | imitates the teacher with Takamoto's L_D = mean \|R_d - μ_T\| (Eq. 4, c_D = 1). TOR and Batch-KL: the second head of the student. GR-KL, whose second head is the student's dispersion: a third linear head on the same feature |
| TOR | Eq. 2 + Eq. 4, c_TOR = c_D = 1, f = sqrt\|.\|, **one threshold** (Eq. 3) for all the horizon steps, computed on the teacher's training residuals of every step pooled (B = 128, α = 1) |
| GR-KL gate | compares the teacher's calibrated likelihood with persistence's (part of the loss, unchanged) |

Students (`src/distloss/models.py`):

| student | architecture | parameters (TOR, Batch-KL, no teacher) | parameters (GR-KL: floor + third head) |
|---|---|---|---|
| `lstm` | one-layer LSTM, 13 units | 1,028 | 1,133 |
| `ode` | Conv1d(1, 16, 5) encoder, 8-head ALiBi reader with learned slopes, field 16-20-16, dopri8 on [0, 1] | 1,035 | 1,161 |

Training (`src/distloss/training.py`): 300 epochs, Adam with a cosine schedule (peak 3e-3, 5 warm-up epochs, decay to
1 % of the peak), batch 128, gradient clipping at 1.0, no early stopping; the final student is the epoch with the
lowest loss on the validation series (split by series, 80/20 of the series of each type). The evaluation datasets are
used only to score the final students.

## Losses

| name | loss (on R_s; + L_D on R_d for every loss with a teacher) |
|---|---|
| `tor` | TOR (Takamoto et al., 2020): (R_s - y)^2 where \|y - μ_T\| < ε, sqrt\|R_s - μ_T\| elsewhere |
| `batchkl_gaussian`, `batchkl_laplace`, `batchkl_jsu` | KL between the distributions (Gaussian / Laplace / Johnson SU) fitted by maximum likelihood, per batch and horizon step, to the residuals R_s - y of the student and μ_T - y of the teacher |
| `grkl_gaussian`, `grkl_laplace`, `grkl_jsu` | Huber(R_s, y) + mean over pairs of g · KL(teacher's calibrated distribution ‖ student's), g the gate; the teacher's distribution is fitted to its training residuals (`calibrate`) |
| `huber`, `mse` | controls without a teacher: Huber(R_s, y), MSE(R_s, y) |

## Conditions

| condition | corpus (split by series) | losses | default seeds (article) | runs per student, default (article) | original block |
|---|---|---|---|---|---|
| `matched` | type-matched corpus | the seven losses | 42-61 (42-51) | 140 (70) | `fnc` (+ `tk` for TOR) |
| `general` | general corpus (Time-300B healthcare) | the seven losses | 42-61 (42-51) | 140 (70) | `ft300b` |
| `no_teacher` | type-matched | `huber`, `mse` | 42-61 (42-51) | 40 (20) | `f2` |
| `general_no_teacher` | general | `huber` | 42-61 (42-51) | 20 (10) | `f3sin` |
| `trivial_teacher` | type-matched, μ_T = last observed value, dispersion 0 | `tor` | 42-61 (42-51) | 20 (10) | `f2b` |
| `loo_<type>` | type-matched without one type (same total number of windows) | `grkl_laplace` | 42-51 (42-46) | 5 × 10 (5 × 5) | `f5_<type>` |
| `loo_<type>_no_teacher` | idem | `huber` | 42-51 (42-46) | 5 × 10 (5 × 5) | `f5_<type>_sin` |
| **total** | | | | **460 per student, 920 in all** (article: 230 per student, 460) | |

`<type>` is one of `covid`, `heart_rate`, `ari`, `births`, `emergency`. `python -m distloss train --article-seeds`
trains only the seeds of the article; `--conditions`, `--losses` and `--seeds` select part of the grid.

Seeds pair every comparison: a seed fixes the initial weights and the batch order, so all the losses and conditions
of a (student, seed) start from the same weights and see the same batches. The new default seeds include those of the
article, so results with more seeds can be compared run by run with the published ones.

## Names

| this package | original code | article |
|---|---|---|
| `lstm` | `lstm_plus-cos` | LSTM |
| `ode` | `ode_plus_a-combo` | ODE |
| `tor` | `tor` | TOR |
| `batchkl_gaussian`, `batchkl_laplace`, `batchkl_jsu` | `kl_v3_normal`, `kl_v3`, `kl_v3_jsu` | Batch-KL, Gaussian / Laplace / Johnson SU |
| `grkl_gaussian`, `grkl_laplace`, `grkl_jsu` | `kl_residuos_normal`, `kl_residuos_laplace`, `kl_residuos` | GR-KL, Gaussian / Laplace / Johnson SU |
| `huber`, `mse` | `huber_y`, `mse_y` | Huber / MSE, no teacher |
| datasets `covid`, `heart_rate`, `ari`, `births`, `emergency` | `covid`, `heart_rate`, `ira`, `nacimientos`, `urgencias` | COVID-19, Heart rate, Resp. inf., Births, Emergency |
| splits `matched_series` / `general_series` / `loo_<type>` | `split_nc` / `split_t300b` / `split_nc_sin_<tipo>` | type-matched / general corpus |

## Equivalence with the original code

The window normalisation is the one change with respect to the code the article's runs were trained with. Those runs
took m_w, s_w from the last 30 steps and passed the older steps through asinh; a later pilot (LSTM, TOR and GR-KL
Laplace, type-matched corpus, Chronos-2, seeds 42-46, 300 epochs) found the statistics of the whole window better
with both losses (mean MAE over the five datasets relative to persistence 0.849 -> 0.832 with TOR and 0.853 -> 0.836
with GR-KL Laplace, 5/5 seeds, also lower on the validation series), while removing asinh alone changed nothing
(±0.2 %). This package normalises the students with the whole window, as in that pilot (which did not include the
ODE student). The GR-KL calibration of the teacher also takes the standard deviation of the whole window as its scale
covariate s_w, so that teacher and student share one s_w; the article and the pilot used the last 30 steps there, so
this calibration was not part of the pilot. Chronos-2 already received each window z-normalised with the statistics
of the whole window, and its labels are unchanged.

Everything else is unchanged: with the same splits and fits, this package gives, for every student and loss, the
same initial weights, batch order, losses and TOR threshold as the original code (checked bit for bit on CPU before
the change of normalisation), and the corpus code reproduces the original splits and Chronos-2 labels. The
calibration fits use the same code as before with the new s_w, so they differ from the article's. The checkpoints of
the article load as they are (same module and parameter names), but they were trained with the old normalisation and
do not reproduce its metrics with this code. On a GPU, training is deterministic for a given card, driver and library
version.

## Compute

Median minutes per 300-epoch run in the article's runs (laptop RTX 3050 shared by 3 LSTM processes; ODE students on
the CPU, one thread per process, 6-9 processes): LSTM 14-19 (Batch-KL Johnson SU 46), ODE 47-56 (Batch-KL Johnson SU
71). The Batch-KL Johnson SU fits its distributions in float64 on the CPU at every batch.
