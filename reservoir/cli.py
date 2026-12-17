"""Command line interface.

Examples::

    python -m reservoir classify --source ucr --dataset JapaneseVowels
    python -m reservoir anomaly --source ucr --dataset ECG5000
    python -m reservoir anomaly --source nab \
        --set reservoir.n_units=500 --set model.smooth_window=20

    # Optuna hyper-parameter optimisation, then evaluation of the best config
    python -m reservoir optimize classify --dataset JapaneseVowels --n-trials 100
    # NAB: tune on several series (macro-averaged validation metric), keep others held out
    python -m reservoir optimize anomaly --source nab_suite --dataset realKnownCause \
        --holdout realAdExchange --n-trials 60
    python -m reservoir optimize anomaly --source ucr --dataset ECG5000 \
        --reservoirs esn,dts_esn --metric pr_auc --save-config results/best.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .experiments import load_anomaly_data, load_classification_data, run_anomaly, run_classification
from .factory import DEFAULT_CLASSIFIER_CONFIG, DEFAULT_DETECTOR_CONFIG, merge_config, set_dotted


DATASET_HELP = (
    "UCR dataset (default ECG5000), NAB series path for --source nab, or for --source nab_suite "
    "comma separated NAB categories/series used for tuning (default realKnownCause)"
)
HOLDOUT_HELP = "nab_suite only: NAB categories/series held out from tuning (e.g. realAdExchange)"


def _parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def load_config(path: str | None, overrides: list[str], default: dict) -> dict:
    user = json.loads(Path(path).read_text()) if path else {}
    base = default
    user_type = user.get("reservoir", {}).get("type")
    if user_type and user_type != default["reservoir"].get("type"):
        # a different reservoir type does not inherit the default reservoir kwargs
        base = {**default, "reservoir": {}}
    config = merge_config(base, user)
    for item in overrides or []:
        key, _, value = item.partition("=")
        set_dotted(config, key.strip(), _parse_value(value.strip()))
    return config


def _common(p: argparse.ArgumentParser):
    p.add_argument("--config", help="JSON config file (merged over the defaults)")
    p.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="override a config entry, e.g. reservoir.n_units=500 (repeatable)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", help="write the results (and config) to this JSON file")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="reservoir", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    c = sub.add_parser("classify", help="time-series classification")
    c.add_argument("--source", default="ucr", choices=["ucr", "synthetic"])
    c.add_argument("--dataset", default="JapaneseVowels", help="UCR/UEA dataset name")
    _common(c)

    a = sub.add_parser("anomaly", help="anomaly detection (trained on normal data only)")
    a.add_argument("--source", default="ucr", choices=["ucr", "nab", "nab_suite", "synthetic", "synthetic_stream", "synthetic_suite"])
    a.add_argument("--dataset", default=None, help=DATASET_HELP)
    a.add_argument("--holdout", default=None, help=HOLDOUT_HELP)
    a.add_argument("--normal-class", default=None, help="UCR class treated as normal (default: majority)")
    _common(a)

    o = sub.add_parser("optimize", help="Optuna hyper-parameter optimisation")
    o.add_argument("task", choices=["classify", "anomaly"])
    o.add_argument("--source", default="ucr",
                   choices=["ucr", "nab", "nab_suite", "synthetic", "synthetic_stream", "synthetic_suite"])
    o.add_argument("--dataset", default=None, help=DATASET_HELP)
    o.add_argument("--holdout", default=None, help=HOLDOUT_HELP)
    o.add_argument("--normal-class", default=None)
    o.add_argument("--n-trials", type=int, default=50)
    o.add_argument("--timeout", type=float, default=None, help="seconds")
    o.add_argument("--metric", default=None,
                   help="classify: accuracy|macro_f1, anomaly: roc_auc|pr_auc|best_f1")
    o.add_argument("--reservoirs", default=",".join(("esn", "dts_esn", "ngrc", "deep_esn")),
                   help="comma separated reservoir types to search")
    o.add_argument("--units", default="100,200,300,500", help="candidate reservoir sizes")
    o.add_argument("--no-structured", action="store_true", help="do not search scr/crj topologies")
    o.add_argument("--no-ip", action="store_true", help="do not search intrinsic plasticity")
    o.add_argument("--no-bidirectional", action="store_true", help="do not search bidirectional reservoirs")
    o.add_argument("--n-folds", type=int, default=3, help="CV folds for classification")
    o.add_argument("--fix", action="append", default=[], metavar="KEY=VALUE",
                   help="fix a config entry in every trial, e.g. reservoir.n_units=300")
    o.add_argument("--storage", default=None, help="Optuna storage URL, e.g. sqlite:///study.db")
    o.add_argument("--study-name", default=None)
    o.add_argument("--save-config", default=None, help="write the best config to this JSON file")
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--output", help="write the results to this JSON file")
    return parser


def run_optimize(args) -> dict:
    import optuna

    from .optimize import SearchSpace, optimize

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    fixed: dict = {}
    for item in args.fix:
        key, _, value = item.partition("=")
        set_dotted(fixed, key.strip(), _parse_value(value.strip()))
    space = SearchSpace(
        reservoir_types=tuple(r.strip() for r in args.reservoirs.split(",") if r.strip()),
        unit_choices=tuple(int(u) for u in args.units.split(",")),
        structured_topologies=not args.no_structured,
        intrinsic_plasticity=not args.no_ip,
        bidirectional=not args.no_bidirectional,
    )
    if args.task == "classify":
        data = load_classification_data(args.source, args.dataset or "JapaneseVowels", seed=args.seed)
        task = "classification"
    else:
        data = load_anomaly_data(args.source, args.dataset, args.normal_class, seed=args.seed,
                                 holdout=getattr(args, "holdout", None))
        task = "anomaly"

    def log(study, trial):
        best = study.best_value if any(t.state.name == "COMPLETE" for t in study.trials) else float("nan")
        # pruned trials keep their last intermediate value, so check the state
        value = f"{trial.value:.4f}" if trial.state.name == "COMPLETE" else trial.state.name.lower()
        print(f"[trial {trial.number:4d}] {value:>8}  best={best:.4f}  "
              f"type={trial.params.get('reservoir_type', '-')}", file=sys.stderr, flush=True)

    study, best = optimize(
        task, data, n_trials=args.n_trials, timeout=args.timeout, metric=args.metric, space=space,
        fixed=fixed, seed=args.seed, n_folds=args.n_folds, storage=args.storage,
        study_name=args.study_name, callbacks=[log],
    )
    result = run_classification(best, data) if task == "classification" else run_anomaly(best, data)
    states = [t.state.name for t in study.trials]
    payload = {
        "metric": study.user_attrs["metric"],
        "best_value": study.best_value,
        "best_params": study.best_trial.params,
        "n_trials": {s: states.count(s) for s in sorted(set(states))},
        "config": best,
        "result": result,
    }
    if args.save_config:
        Path(args.save_config).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_config).write_text(json.dumps(best, indent=2))
    return payload


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "optimize":
        payload = run_optimize(args)
    elif args.command == "classify":
        config = load_config(args.config, args.set, DEFAULT_CLASSIFIER_CONFIG)
        data = load_classification_data(args.source, args.dataset, seed=args.seed)
        result = run_classification(config, data)
    else:
        config = load_config(args.config, args.set, DEFAULT_DETECTOR_CONFIG)
        data = load_anomaly_data(args.source, args.dataset, args.normal_class, seed=args.seed,
                                 holdout=getattr(args, "holdout", None))
        result = run_anomaly(config, data)
    if args.command != "optimize":
        payload = {"config": config, "result": result}
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text)
    return payload


if __name__ == "__main__":
    main()
