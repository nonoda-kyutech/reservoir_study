"""Command line interface.

Examples::

    python -m reservoir classify --source ucr --dataset JapaneseVowels
    python -m reservoir anomaly --source ucr --dataset ECG5000
    python -m reservoir anomaly --source nab \
        --set reservoir.n_units=500 --set model.smooth_window=20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiments import load_anomaly_data, load_classification_data, run_anomaly, run_classification
from .factory import DEFAULT_CLASSIFIER_CONFIG, DEFAULT_DETECTOR_CONFIG, merge_config, set_dotted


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
    a.add_argument("--source", default="ucr", choices=["ucr", "nab", "synthetic", "synthetic_stream"])
    a.add_argument("--dataset", default=None, help="UCR dataset (default ECG5000) or NAB series path")
    a.add_argument("--normal-class", default=None, help="UCR class treated as normal (default: majority)")
    _common(a)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "classify":
        config = load_config(args.config, args.set, DEFAULT_CLASSIFIER_CONFIG)
        data = load_classification_data(args.source, args.dataset, seed=args.seed)
        result = run_classification(config, data)
    else:
        config = load_config(args.config, args.set, DEFAULT_DETECTOR_CONFIG)
        data = load_anomaly_data(args.source, args.dataset, args.normal_class, seed=args.seed)
        result = run_anomaly(config, data)
    payload = {"config": config, "result": result}
    text = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text)
    return payload


if __name__ == "__main__":
    main()
