import json
import warnings

import numpy as np
import pytest

optuna = pytest.importorskip("optuna")

from reservoir.cli import main  # noqa: E402
from reservoir.experiments import ClassificationData  # noqa: E402
from reservoir.factory import build_classifier, build_detector  # noqa: E402
from reservoir.optimize import SearchSpace, optimize, suggest_reservoir  # noqa: E402

warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)
SMALL = SearchSpace(unit_choices=(20, 40))


@pytest.fixture(scope="module")
def small_clf(clf_data):
    X_tr, y_tr, X_te, y_te = clf_data
    return ClassificationData(X_tr[:60], y_tr[:60], X_te[:40], y_te[:40])


@pytest.mark.parametrize("kind", ["esn", "dts_esn", "ngrc", "deep_esn"])
def test_sampled_configs_are_buildable(kind):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(10):
        trial = study.ask()
        cfg = suggest_reservoir(trial, kind, SMALL, "anomaly_timestep")
        res = build_classifier({"reservoir": cfg}).reservoir
        assert res.fit_transform([np.zeros((5, 2))])[0].shape[0] == 5


def test_optimize_classification(small_clf):
    study, best = optimize("classification", small_clf, n_trials=6, space=SMALL, n_folds=2,
                           fixed={"reservoir": {"n_units": 30}})
    assert 0.0 <= study.best_value <= 1.0
    if best["reservoir"]["type"] not in ("ngrc", "bidirectional"):
        assert best["reservoir"]["n_units"] == 30  # fixed parameter respected
    assert build_classifier(best).fit(small_clf.X_train, small_clf.y_train).score(
        small_clf.X_test, small_clf.y_test) >= 0.0


def test_optimize_anomaly_uses_validation_only(anomaly_data):
    calls = {"test_scored": False}

    class Guard(list):  # raises if the optimiser touches the test split
        def __iter__(self):
            calls["test_scored"] = True
            return super().__iter__()

    data = type(anomaly_data)(**{**vars(anomaly_data), "X_test": Guard(anomaly_data.X_test)})
    study, best = optimize("anomaly", data, n_trials=5, space=SMALL, metric="pr_auc")
    assert not calls["test_scored"]
    assert study.best_value > 0
    build_detector(best).fit(data.X_train)


def test_optimize_stream(anomaly_stream):
    space = SearchSpace(reservoir_types=("esn", "ngrc"), unit_choices=(20,), intrinsic_plasticity=False)
    study, best = optimize("anomaly", anomaly_stream, n_trials=4, space=space)
    assert best["model"]["method"] in ("prediction", "state_mahalanobis")
    assert best["reservoir"]["type"] != "bidirectional"


def test_invalid_arguments(small_clf):
    with pytest.raises(ValueError):
        optimize("classification", small_clf, n_trials=1, metric="roc_auc")
    with pytest.raises(ValueError):
        optimize("regression", small_clf, n_trials=1)


def test_cli_optimize(tmp_path):
    out, best = tmp_path / "r.json", tmp_path / "best.json"
    main(["optimize", "anomaly", "--source", "synthetic", "--n-trials", "3", "--units", "20",
          "--reservoirs", "esn,dts_esn", "--output", str(out), "--save-config", str(best)])
    payload = json.loads(out.read_text())
    assert {"best_value", "best_params", "config", "result"} <= payload.keys()
    assert "roc_auc" in payload["result"]["test"]
    main(["anomaly", "--source", "synthetic", "--config", str(best)])  # best config is reusable
