import json
import warnings

import numpy as np
import pytest

from reservoir.cli import main
from reservoir.data import AnomalyStream, StreamSuite, make_anomaly_stream
from reservoir.data.nab import resolve_nab_series
from reservoir.experiments import load_anomaly_data, macro_average, run_anomaly

CFG = {"reservoir": {"type": "esn", "n_units": 30, "include_input": True, "seed": 0},
       "model": {"method": "prediction", "smooth_window": 5}}


@pytest.fixture(scope="module")
def suite():
    return StreamSuite(
        streams=[make_anomaly_stream(length=2000, n_anomalies=6, seed=s) for s in (0, 1, 2)],
        holdout=[make_anomaly_stream(length=2000, n_anomalies=6, seed=9)],
    )


def test_tuning_streams_skip_series_without_val_anomaly(suite):
    quiet = make_anomaly_stream(length=2000, n_anomalies=6, seed=3)
    quiet.labels[quiet.segment("val")] = 0
    s = StreamSuite(streams=suite.streams + [quiet])
    assert len(s.tuning_streams()) == 3


def test_macro_average():
    out = macro_average([{"roc_auc": 0.8, "f1": 0.5}, {"roc_auc": 0.6}, {"f1": 0.1}])
    assert out["roc_auc"] == pytest.approx(0.7) and out["f1"] == pytest.approx(0.3)
    assert out["n_series"] == 2


def test_run_anomaly_suite(suite):
    res = run_anomaly(CFG, suite)
    assert len(res["per_series"]) == 3 and len(res["holdout_per_series"]) == 1
    aucs = [r["test"]["roc_auc"] for r in res["per_series"].values()]
    assert res["test"]["roc_auc"] == pytest.approx(np.mean(aucs))
    assert res["holdout"]["roc_auc"] > 0.6


def test_holdout_evaluation_uses_no_labels(suite):
    """Labels of the evaluated part of a hold-out series must not affect its threshold.

    (Training-segment labels are used, as for every NAB series, only to drop
    anomaly windows from the training data.)"""
    a = run_anomaly(CFG, StreamSuite(streams=suite.streams[:1], holdout=suite.holdout))
    held = suite.holdout[0]
    labels = held.labels.copy()
    labels[held.train_end:] = 1 - labels[held.train_end:]
    flipped = AnomalyStream(held.values, labels, held.timestamps, held.train_end, held.val_end, held.name)
    b = run_anomaly(CFG, StreamSuite(streams=suite.streams[:1], holdout=[flipped]))
    ta = next(iter(a["holdout_per_series"].values()))["threshold"]
    tb = next(iter(b["holdout_per_series"].values()))["threshold"]
    assert ta == tb


def test_optimize_suite_never_touches_holdout(suite):
    optuna = pytest.importorskip("optuna")
    from reservoir.optimize import SearchSpace, optimize

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

    class Exploding(AnomalyStream):
        def normal_train_segments(self, min_length=50):
            raise AssertionError("hold-out series used during optimisation")

    h = suite.holdout[0]
    guarded = StreamSuite(streams=suite.streams,
                          holdout=[Exploding(h.values, h.labels, h.timestamps, h.train_end, h.val_end)])
    space = SearchSpace(reservoir_types=("esn",), unit_choices=(20,), intrinsic_plasticity=False)
    study, best = optimize("anomaly", guarded, n_trials=4, space=space)
    completed = [t for t in study.trials if t.state.name == "COMPLETE"]
    assert completed and len(completed[0].user_attrs["per_series"]) == 3
    assert study.best_value == pytest.approx(np.mean(list(study.best_trial.user_attrs["per_series"].values())))
    assert best["model"]["method"] in ("prediction", "state_mahalanobis")


def test_resolve_nab_series_mixes_categories_and_files(monkeypatch):
    import reservoir.data.nab as nab

    monkeypatch.setattr(nab, "list_nab_series", lambda c, root=None: [f"{c}/a.csv", f"{c}/b.csv"])
    assert resolve_nab_series("catA, catB/x.csv,catA") == ["catA/a.csv", "catA/b.csv", "catB/x.csv"]


def test_cli_suite(tmp_path):
    out = tmp_path / "r.json"
    main(["anomaly", "--source", "synthetic_suite", "--holdout", "yes",
          "--set", "reservoir.n_units=30", "--output", str(out)])
    res = json.loads(out.read_text())["result"]
    assert {"val", "test", "holdout", "per_series"} <= res.keys()
    assert isinstance(load_anomaly_data("synthetic_suite"), StreamSuite)
