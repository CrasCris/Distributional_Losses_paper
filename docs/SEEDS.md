# Seeds and other fixed choices

| what | seed / rule | where |
|---|---|---|
| Time-300B sample: 3 % of all windows | `numpy.random.default_rng(42).choice` | `data/corpora.py: general_window_split` |
| Time-300B window split, 80/20 (the windows are then re-split by series) | `sklearn.model_selection.train_test_split(..., random_state=42)` | idem |
| Type-matched corpus: 2 379 windows per type, then shuffled | `default_rng(42)` (one generator, types in the order covid, heart rate, respiratory, births, emergency) | `matched_window_split` |
| Split by series, 80/20 of the series of each type (both corpora) | `default_rng(42)`, types visited in the alphabetical order of their original names (covid, heart_rate, ira, nacimientos, urgencias) | `series_split` |
| Leave-one-type-out: extra windows drawn from the same series | `default_rng(42)` | `build_loo` |
| VitalDB cases | `pandas.DataFrame.sample(200, random_state=0)` over the Solar8000/HR tracks (list shipped) | `data/vitaldb_hr_pick.csv` |
| Model seeds | default 42–61 (leave-one-type-out: 42–51); the article used 42–51 (42–46), `--article-seeds`. Each seed fixes the initial weights (`seed_everything` before the model is built) and the batch order (a seeded `torch.Generator` for the shuffle) | `config.py`, `utils.py`, `training.py` |
| Chronos-2 labelling | `torch.manual_seed(42)` before loading (the model is deterministic) | `teachers.py` |
| GPU determinism | `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic`, `use_deterministic_algorithms(True, warn_only=True)` | `utils.py` |
