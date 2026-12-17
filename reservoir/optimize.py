"""Hyper-parameter optimisation with Optuna.

The search is *define-by-run*: every trial samples a reservoir type, its
parameters (topology, leak rates, IP, ...) and the task-specific model
parameters, builds the model through :mod:`reservoir.factory` and evaluates it
on data that never includes the test split:

* classification – stratified k-fold cross-validation on the training set
  (intermediate fold scores are reported so that unpromising trials are pruned);
* anomaly detection – the model is fitted on normal data only and scored on
  the labelled validation split (``AnomalyDataset.X_val`` / the validation
  segment of an ``AnomalyStream``).

The best configuration is a plain ``dict`` that can be written to JSON and used
with ``python -m reservoir ... --config best.json``.
"""

from __future__ import annotations

import inspect
import math
import warnings
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .data import AnomalyDataset, AnomalyStream, StreamSuite
from .experiments import ClassificationData, fit_score_stream
from .factory import build_classifier, build_detector, merge_config
from .metrics import anomaly_report, classification_report
from .reservoirs import RESERVOIRS

try:  # optuna is an optional dependency
    import optuna
except ImportError:  # pragma: no cover
    optuna = None

RESERVOIR_TYPES = ("esn", "dts_esn", "ngrc", "deep_esn")
CLASSIFICATION_METRICS = ("accuracy", "macro_f1")
ANOMALY_METRICS = ("roc_auc", "pr_auc", "best_f1")


def _require_optuna():
    if optuna is None:  # pragma: no cover
        raise ImportError("Optuna is required: pip install optuna")


@dataclass
class SearchSpace:
    """Options that restrict the search space.

    reservoir_types : reservoir families to consider.
    unit_choices : candidate reservoir sizes (per layer for Deep ESN).
    structured_topologies : also try the deterministic ``scr`` / ``crj`` topologies.
    intrinsic_plasticity : also try IP.
    bidirectional : also try the bidirectional wrapper (classification and
        sequence-level anomaly detection only).
    representations : classification representations to consider.
    anomaly_methods : anomaly scoring methods to consider (``None`` = all valid).
    """

    reservoir_types: Sequence[str] = RESERVOIR_TYPES
    unit_choices: Sequence[int] = (100, 200, 300, 500)
    structured_topologies: bool = True
    intrinsic_plasticity: bool = True
    bidirectional: bool = True
    representations: Sequence[str] = ("last", "mean", "last_mean", "mean_std", "model_space")
    anomaly_methods: Sequence[str] | None = None


# --------------------------------------------------------------------------
# reservoir search spaces
# --------------------------------------------------------------------------
def _suggest_esn_common(trial, space: SearchSpace, prefix: str = "") -> dict:
    p = prefix
    cfg = {
        "n_units": trial.suggest_categorical(f"{p}n_units", list(space.unit_choices)),
        "spectral_radius": trial.suggest_float(f"{p}spectral_radius", 0.1, 1.5),
        "input_scaling": trial.suggest_float(f"{p}input_scaling", 0.01, 5.0, log=True),
        "bias_scaling": trial.suggest_float(f"{p}bias_scaling", 0.0, 1.0),
    }
    topologies = ["random", "scr", "crj"] if space.structured_topologies else ["random"]
    topology = trial.suggest_categorical(f"{p}topology", topologies)
    cfg["topology"] = topology
    if topology == "random":
        cfg["density"] = trial.suggest_float(f"{p}density", 0.01, 0.5, log=True)
    else:
        cfg["input_weights"] = trial.suggest_categorical(f"{p}input_weights", ["uniform", "pi_sign"])
        if topology == "crj":
            jump = trial.suggest_int(f"{p}jump_size", 2, 30)
            cfg["topology_kwargs"] = {
                "jump_size": min(jump, cfg["n_units"] - 1),
                "jump_ratio": trial.suggest_float(f"{p}jump_ratio", 0.05, 1.0),
            }
    if space.intrinsic_plasticity and trial.suggest_categorical(f"{p}ip", [False, True]):
        cfg.update(
            intrinsic_plasticity=True,
            ip_std=trial.suggest_float(f"{p}ip_std", 0.05, 0.6),
            ip_lr=trial.suggest_float(f"{p}ip_lr", 1e-5, 1e-2, log=True),
            ip_epochs=trial.suggest_int(f"{p}ip_epochs", 1, 3),
        )
    return cfg


def suggest_reservoir(trial, kind: str, space: SearchSpace, task: str) -> dict:
    """Sample a reservoir configuration of type ``kind``."""
    if kind == "esn":
        cfg = {"type": "esn", **_suggest_esn_common(trial, space)}
        cfg["leak_rate"] = trial.suggest_float("leak_rate", 0.01, 1.0, log=True)
    elif kind == "dts_esn":
        cfg = {"type": "dts_esn", **_suggest_esn_common(trial, space)}
        cfg["leak_max"] = trial.suggest_float("leak_max", 0.1, 1.0)
        ratio = trial.suggest_float("leak_min_ratio", 1e-3, 1.0, log=True)
        cfg["leak_min"] = max(cfg["leak_max"] * ratio, 1e-4)
    elif kind == "ngrc":
        cfg = {
            "type": "ngrc",
            "delays": trial.suggest_int("delays", 1, 10),
            "stride": trial.suggest_int("stride", 1, 10),
            "order": trial.suggest_int("order", 1, 3),
        }
    elif kind == "deep_esn":
        n_layers = trial.suggest_int("n_layers", 2, 4)
        base = _suggest_esn_common(trial, space)
        leak = trial.suggest_float("leak_rate", 0.01, 1.0, log=True)
        decay = trial.suggest_float("leak_decay", 0.2, 1.0)
        cfg = {
            "type": "deep_esn",
            **base,
            "n_layers": n_layers,
            "leak_rate": [max(leak * decay**l, 1e-3) for l in range(n_layers)],
            "inter_scaling": trial.suggest_float("inter_scaling", 0.05, 2.0, log=True),
        }
    else:
        raise ValueError(f"Unknown reservoir type {kind!r}")
    if task == "anomaly_timestep" and kind != "ngrc":
        cfg["include_input"] = trial.suggest_categorical("include_input", [True, False])
    return cfg


# --------------------------------------------------------------------------
# model search spaces
# --------------------------------------------------------------------------
def suggest_classifier_model(trial, kind: str, space: SearchSpace) -> dict:
    # Optuna needs a fixed choice set per parameter name, so NG-RC (no "last")
    # uses its own parameter.
    if kind == "ngrc" and "last" in space.representations:
        reps = [r for r in space.representations if r != "last"]
        rep = trial.suggest_categorical("representation_ngrc", reps)
    else:
        rep = trial.suggest_categorical("representation", list(space.representations))
    model = {"representation": rep, "alpha": trial.suggest_float("alpha", 1e-4, 1e3, log=True)}
    if rep == "model_space":
        model["representation_kwargs"] = {
            "n_components": trial.suggest_int("ms_components", 10, 75),
            "ridge": trial.suggest_float("ms_ridge", 1e-3, 10.0, log=True),
        }
    return model


def suggest_detector_model(
    trial, kind: str, space: SearchSpace, stream: bool, min_length: int, causal: bool, warmup: int
) -> dict:
    methods = list(space.anomaly_methods or ("prediction", "state_mahalanobis", "repr_mahalanobis"))
    if stream:
        methods = [m for m in methods if m != "repr_mahalanobis"]
    # non-causal reservoirs only support sequence-level scores (fixed, not sampled)
    method = trial.suggest_categorical("method", methods) if causal else "repr_mahalanobis"
    max_washout = max(min(50, min_length // 3), 0)
    model = {
        "method": method,
        "washout": max(trial.suggest_int("washout", 0, max_washout), warmup) if max_washout else warmup,
        "shrinkage": trial.suggest_float("shrinkage", 1e-4, 1.0, log=True),
    }
    if method == "prediction":
        model["alpha"] = trial.suggest_float("alpha", 1e-8, 1.0, log=True)
    if method == "repr_mahalanobis":
        model["representation"] = trial.suggest_categorical(
            "anomaly_representation", ["mean", "last_mean", "mean_std"]
        )
    elif stream:
        model["smooth_window"] = trial.suggest_int("smooth_window", 1, 200, log=True)
    else:
        model["aggregate"] = trial.suggest_categorical("aggregate", ["mean", "max"])
    return model


# --------------------------------------------------------------------------
# objectives
# --------------------------------------------------------------------------
def _ngrc_warmup(res_cfg: dict) -> int:
    if res_cfg.get("type") == "ngrc":
        return (res_cfg.get("delays", 2) - 1) * res_cfg.get("stride", 1)
    return 0


def _set_default_seed(config: dict, seed: int) -> None:
    """Fix the reservoir seed (of the wrapped reservoir for wrappers) unless given."""
    res = config["reservoir"]
    while isinstance(res.get("reservoir"), dict):
        res = res["reservoir"]
    if res.get("type") != "ngrc":
        res.setdefault("seed", seed)


def _min_train_length(data) -> int:
    if isinstance(data, StreamSuite):
        return min(_min_train_length(s) for s in data.tuning_streams())
    if isinstance(data, AnomalyStream):
        return min(len(x) for x in data.normal_train_segments())
    return min(len(x) for x in data.X_train)


def _sample_config(trial, task, space, fixed, data=None):
    kinds = list(space.reservoir_types)
    kind = trial.suggest_categorical("reservoir_type", kinds) if len(kinds) > 1 else kinds[0]
    if task == "classification":
        res = suggest_reservoir(trial, kind, space, task)
        bidir = space.bidirectional and kind != "ngrc" and trial.suggest_categorical("bidirectional", [False, True])
        if bidir:
            res = {"type": "bidirectional", "reservoir": res}
        config = {"reservoir": res, "model": suggest_classifier_model(trial, kind, space)}
    else:
        stream = isinstance(data, (AnomalyStream, StreamSuite))
        res = suggest_reservoir(trial, kind, space, "anomaly_timestep")
        bidir = (
            not stream and space.bidirectional and kind != "ngrc"
            and trial.suggest_categorical("bidirectional", [False, True])
        )
        if bidir:
            res.pop("include_input", None)
            res = {"type": "bidirectional", "reservoir": res}
        min_length = _min_train_length(data)
        model = suggest_detector_model(trial, kind, space, stream, min_length, not bidir, _ngrc_warmup(res))
        config = {"reservoir": res, "model": model}
    return _apply_fixed(config, fixed or {})


def _accepts(cls, key: str) -> bool:
    params = inspect.signature(cls.__init__).parameters
    return key in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def _apply_fixed(config: dict, fixed: dict) -> dict:
    """Merge user-fixed values into a sampled config.

    Fixed reservoir values go to the wrapped reservoir of wrappers and are
    skipped for reservoir types that do not have that parameter (e.g.
    ``n_units`` for NG-RC), unless the fixed values select the type themselves.
    """
    fixed = dict(fixed)
    fixed_res = dict(fixed.pop("reservoir", {}) or {})
    config = merge_config(config, fixed)
    if not fixed_res:
        return config
    if "type" in fixed_res:
        config["reservoir"] = fixed_res
        return config
    node = config["reservoir"]
    while isinstance(node.get("reservoir"), dict):
        node = node["reservoir"]
    cls = RESERVOIRS[node["type"]]
    for key, value in fixed_res.items():
        if _accepts(cls, key):
            node[key] = value
    return config


def classification_objective(
    data: ClassificationData,
    space: SearchSpace | None = None,
    metric: str = "accuracy",
    n_folds: int = 3,
    fixed: dict | None = None,
    seed: int = 0,
) -> Callable:
    """Objective maximising the cross-validated ``metric`` on the training split."""
    _require_optuna()
    space = space or SearchSpace()
    y = np.asarray(data.y_train)
    min_class = int(np.min(np.unique(y, return_counts=True)[1]))
    folds = list(
        StratifiedKFold(n_splits=max(2, min(n_folds, min_class)), shuffle=True, random_state=seed).split(
            np.zeros(len(y)), y
        )
    )

    def objective(trial):
        config = _sample_config(trial, "classification", space, fixed)
        _set_default_seed(config, seed)
        trial.set_user_attr("config", config)
        scores = []
        for k, (tr, va) in enumerate(folds):
            try:
                clf = build_classifier(config).fit([data.X_train[i] for i in tr], y[tr])
                pred = clf.predict([data.X_train[i] for i in va])
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                raise optuna.TrialPruned(f"invalid configuration: {exc}") from exc
            scores.append(classification_report(y[va], pred)[metric])
            trial.report(float(np.mean(scores)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    return objective


def _val_metric(labels: np.ndarray, scores: np.ndarray, metric: str) -> float:
    if not np.isfinite(scores).any():
        raise optuna.TrialPruned("no finite scores")
    value = anomaly_report(labels, scores).get(metric)
    if value is None or not math.isfinite(value):
        raise optuna.TrialPruned("metric undefined on the validation split")
    return float(value)


def anomaly_objective(
    data: AnomalyDataset | AnomalyStream | StreamSuite,
    space: SearchSpace | None = None,
    metric: str = "roc_auc",
    fixed: dict | None = None,
    seed: int = 0,
) -> Callable:
    """Objective: fit on normal data, maximise ``metric`` on the labelled validation split.

    For a :class:`StreamSuite` one model per tuning series is fitted with the
    sampled hyper-parameters and the objective is the macro average of the
    validation metric over the series whose validation segment contains an
    anomaly. The running average is reported after every series so that
    unpromising trials are pruned early. Held-out series are never touched.
    """
    _require_optuna()
    space = space or SearchSpace()
    if isinstance(data, StreamSuite):
        streams = data.tuning_streams()
        if not streams:
            raise ValueError("no tuning series has an anomaly in its validation segment")
    else:
        streams = [data] if isinstance(data, AnomalyStream) else None

    def objective(trial):
        config = _sample_config(trial, "anomaly", space, fixed, data)
        _set_default_seed(config, seed)
        trial.set_user_attr("config", config)
        try:
            if streams is None:
                det = build_detector(config)
                det.fit(data.X_train)
                return _val_metric(data.y_val, det.score_samples(data.X_val), metric)
            values = []
            for i, stream in enumerate(streams):
                _, scores = fit_score_stream(config, stream)
                val = stream.segment("val")
                values.append(_val_metric(stream.labels[val], scores[val], metric))
                if len(streams) > 1:
                    trial.report(float(np.mean(values)), i)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
            if len(streams) > 1:
                trial.set_user_attr("per_series", dict(zip((s.name for s in streams), values)))
            return float(np.mean(values))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            raise optuna.TrialPruned(f"invalid configuration: {exc}") from exc

    return objective


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def optimize(
    task: str,
    data,
    n_trials: int = 50,
    timeout: float | None = None,
    metric: str | None = None,
    space: SearchSpace | None = None,
    fixed: dict | None = None,
    seed: int = 0,
    n_folds: int = 3,
    storage: str | None = None,
    study_name: str | None = None,
    show_progress_bar: bool = False,
    callbacks=None,
):
    """Run an Optuna study and return ``(study, best_config)``.

    ``task`` is ``"classification"`` or ``"anomaly"``. ``fixed`` is merged over
    every sampled configuration (e.g. ``{"reservoir": {"n_units": 300}}``).
    """
    _require_optuna()
    if task == "classification":
        metric = metric or "accuracy"
        if metric not in CLASSIFICATION_METRICS:
            raise ValueError(f"metric must be one of {CLASSIFICATION_METRICS}")
        objective = classification_objective(data, space, metric, n_folds, fixed, seed)
    elif task == "anomaly":
        metric = metric or "roc_auc"
        if metric not in ANOMALY_METRICS:
            raise ValueError(f"metric must be one of {ANOMALY_METRICS}")
        objective = anomaly_objective(data, space, metric, fixed, seed)
    else:
        raise ValueError("task must be 'classification' or 'anomaly'")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True, group=True)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
        storage=storage,
        study_name=study_name,
        load_if_exists=storage is not None,
    )
    study.set_user_attr("metric", metric)
    study.optimize(
        objective, n_trials=n_trials, timeout=timeout,
        show_progress_bar=show_progress_bar, callbacks=callbacks,
    )
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("no trial completed successfully")
    return study, study.best_trial.user_attrs["config"]
