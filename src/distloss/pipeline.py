"""``python -m distloss run-all`` and ``python -m distloss smoke-test``: the steps of the experiments, in order (each step
can also be run alone; see README.md)."""

from argparse import Namespace

from distloss.config import OUTPUTS_DIR


def run_all(a) -> int:
    """Download and prepare the data, build the corpora, label them with Chronos-2, calibrate GR-KL, train every run of
    both students and score them, in this process (for parallel training, use the commands of README.md)."""
    from distloss import evaluation, experiments
    from distloss.data import corpora, download, prepare
    download.main()
    prepare.main()
    corpora.main(Namespace(what=["general", "matched"]))
    corpora.label(Namespace(what=["all"], device=a.device))
    corpora.main(Namespace(what=["series_split", "loo"], device=a.device))
    experiments.calibrate_all()
    for student in experiments.STUDENTS:
        experiments.train(Namespace(student=student, conditions=None, losses=None, seeds=None,
                                    article_seeds=a.article_seeds, epochs=None, max_train=None, out=None,
                                    device=a.device, threads=0))
    return evaluation.main(Namespace(conditions=None, epochs=None, runs=None, device=a.device))


def smoke(a) -> int:
    """The chain on a small sample: the type-matched corpus, Chronos-2 labels of its first n windows, the three GR-KL
    calibrations and a few epochs of every loss (the seven with a teacher, the trivial teacher and the two controls)."""
    import torch  # noqa: F401  (before numpy)

    from distloss.calibration import fit_teacher
    from distloss.data import corpora, prepare
    from distloss.experiments import trivial_teacher
    from distloss.losses import ALL_LOSSES, GRKL_FAMILY
    from distloss.teachers import label_windows, load_chronos2
    from distloss.training import teacher_inputs, train
    from distloss.utils import DEVICE

    import shutil
    out = OUTPUTS_DIR / "smoke"
    shutil.rmtree(out, ignore_errors=True)                # a fresh start (training resumes from saved states)
    out.mkdir(parents=True)
    n = a.n
    if not prepare.MATCHED_SERIES.exists():
        raise SystemExit(f"{prepare.MATCHED_SERIES} not found: run `python -m distloss data download` and "
                         "`python -m distloss data prepare --sources matched` first")
    z = corpora.matched_window_split()
    z = {k: (v[:n] if k.endswith("_tr") else v[:max(n // 4, 1)]) for k, v in z.items()}
    print(f"  corpus: {len(z['y_tr'])} training / {len(z['y_va'])} validation windows", flush=True)
    model = load_chronos2(a.device)
    for side in ("tr", "va"):
        z[f"mu_{side}"], z[f"d_{side}"] = label_windows(model, z[f"X_{side}"], verbose=False)
    del model
    fits = {fam: fit_teacher(z, fam) for fam in ("normal", "laplace", "jsu")}
    device = a.device or DEVICE
    runs = [(loss, z) for loss in ALL_LOSSES] + [("tor", trivial_teacher(z))]
    for i, (loss, zz) in enumerate(runs):
        tag = f"{a.student}_{loss}" + ("_trivial" if i == len(runs) - 1 else "")
        inp = teacher_inputs(loss, zz, fits[GRKL_FAMILY[loss]] if loss in GRKL_FAMILY else None)
        row = train(a.student, loss, 42, zz, inp, lambda e, _t=tag: out / f"{_t}_s42_e{e}.pth", out / "state" / f"{tag}.pt",
                    epochs=a.epochs, device=device, verbose=False)
        print(f"  {tag}: {row['params']} parameters, best epoch {row['best_epoch']}, validation loss "
              f"{row['best_val_loss']:.4f}", flush=True)
    return 0
