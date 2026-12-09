"""Command line: ``python -m distloss <command>`` (or ``distloss <command>`` once installed).

    data download | prepare | status   the raw sources and the processed series (data/)
    corpus                             the distillation corpora and their splits (cache/corpora, cache/splits)
    label                              Chronos-2 labels of the corpora (cache/labels)
    calibrate                          GR-KL calibration fits (cache/fits)
    train                              the students of every condition (outputs/runs)
    evaluate                           the trained students on the five healthcare datasets (outputs/evaluation)
    run-all                            every step above, in order, in one process
    smoke-test                         the whole chain on a small sample, two epochs per loss

Options of each command: ``python -m distloss <command> --help``.
"""

import argparse
import sys


def cmd_data(a):
    from distloss.data import download, prepare
    if a.action == "download":
        download.main(a.sources, a.manual_ok)
    elif a.action == "prepare":
        prepare.main(a.sources)
    else:
        download.status()


def cmd_corpus(a):
    from distloss.data import corpora
    corpora.main(a)


def cmd_label(a):
    from distloss import teachers
    teachers.main(a)


def cmd_calibrate(a):
    from distloss import experiments
    experiments.calibrate_all(a)


def cmd_train(a):
    from distloss import experiments
    experiments.train(a)


def cmd_evaluate(a):
    from distloss import evaluation
    return evaluation.main(a)


def cmd_smoke(a):
    from distloss import pipeline
    return pipeline.smoke(a)


def cmd_all(a):
    from distloss import pipeline
    return pipeline.run_all(a)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="distloss", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("data", help="download the raw sources / build the processed series (docs/DATA.md)")
    p.add_argument("action", choices=["download", "prepare", "status"])
    p.add_argument("--sources", nargs="*", default=None,
                   help="download: source keys (default: all); prepare: ins_covid bidmc32hr rki_ari dane_births "
                        "hus_emergency matched (default: the five evaluation datasets and the matched corpus)")
    p.add_argument("--manual-ok", action="store_true", help="do not stop at sources that need a manual download")
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("corpus", help="build the distillation corpora and their splits -> cache/corpora/, cache/splits/")
    p.add_argument("what", nargs="*", default=["all"], help="all | general | matched | series_split | loo")
    p.add_argument("--device", default=None, help="loo labels its new windows with Chronos-2")
    p.set_defaults(func=cmd_corpus)

    p = sub.add_parser("label", help="label the corpora with Chronos-2 (GPU recommended) -> cache/labels/")
    p.add_argument("what", nargs="*", default=["all"], help="all | general | matched")
    p.add_argument("--device", default=None)
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("calibrate", help="the GR-KL calibration fits of every split -> cache/fits/")
    p.add_argument("--force", action="store_true", help="fit again even if the file exists")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("train", help="train the students of every condition (resumable; run several processes)")
    p.add_argument("--student", choices=["lstm", "ode"], required=True)
    p.add_argument("--conditions", default=None, help="comma-separated conditions (default: all; see docs/EXPERIMENTS.md)")
    p.add_argument("--losses", default=None, help="comma-separated losses (default: those of each condition)")
    p.add_argument("--seeds", default=None, help="comma-separated seeds (default: config.SEEDS / config.SEEDS_LOO)")
    p.add_argument("--article-seeds", action="store_true", help="only the seeds of the article (42-51; LOO 42-46)")
    p.add_argument("--epochs", type=int, default=None, help="override the number of epochs (smoke tests)")
    p.add_argument("--max-train", type=int, default=None, help="use only the first N training windows (smoke tests)")
    p.add_argument("--out", default=None, help="output folder (default: outputs/runs)")
    p.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    p.add_argument("--threads", type=int, default=0, help="CPU threads of this process (0: torch's default)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="score the trained students on the five healthcare datasets")
    p.add_argument("--conditions", default=None, help="comma-separated conditions (default: all)")
    p.add_argument("--epochs", default=None,
                   help="comma-separated checkpoint epochs to score (default: 300, the final students; the milestones "
                        "are 20,50,100,200,300)")
    p.add_argument("--runs", default=None, help="folder of the trained students (default: outputs/runs)")
    p.add_argument("--device", default=None)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("run-all", help="every step, in order, in this process (for parallel runs see README.md)")
    p.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    p.add_argument("--article-seeds", action="store_true", help="only the seeds of the article (42-51; LOO 42-46)")
    p.set_defaults(func=cmd_all)

    p = sub.add_parser("smoke-test", help="the whole chain on a small sample (corpus, labels, fits, 2 epochs per loss)")
    p.add_argument("--n", type=int, default=512, help="training windows (validation: n // 4)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--student", choices=["lstm", "ode"], default="lstm")
    p.add_argument("--device", default=None)
    p.set_defaults(func=cmd_smoke)
    return ap


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    a = build_parser().parse_args(argv)
    if a.command != "data":
        import torch  # noqa: F401  (torch before numpy: see distloss/__init__.py)
    return a.func(a) or 0


if __name__ == "__main__":
    sys.exit(main())
