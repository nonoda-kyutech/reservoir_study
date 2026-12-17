import numpy as np

from reservoir.data import SequenceScaler, load_ts, make_anomaly_split
from reservoir.data.nab import windows_to_labels
from reservoir.utils import as_sequences, pad_batch, unpad

TS = """# comment
@problemName Toy
@univariate false
@dimensions 2
@equalLength false
@classLabel true a b
@data
1,2,3:4,5,6:a
1,2:3,4:b
"""


def test_load_ts(tmp_path):
    p = tmp_path / "toy.ts"
    p.write_text(TS)
    X, y = load_ts(p)
    assert [x.shape for x in X] == [(3, 2), (2, 2)]
    assert list(y) == ["a", "b"]
    np.testing.assert_allclose(X[0][:, 1], [4, 5, 6])


def test_as_sequences_and_padding(rng):
    seqs = as_sequences([rng.normal(size=5), rng.normal(size=(3, 1))])
    assert [s.shape for s in seqs] == [(5, 1), (3, 1)]
    Xp, lengths = pad_batch(seqs)
    assert Xp.shape == (2, 5, 1) and list(lengths) == [5, 3]
    for a, b in zip(unpad(Xp, lengths), seqs):
        np.testing.assert_array_equal(a, b)


def test_scaler(rng):
    seqs = [rng.normal(3, 2, size=(50, 2)) for _ in range(4)]
    z = np.concatenate(SequenceScaler().fit_transform(seqs))
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-8)
    np.testing.assert_allclose(z.std(0), 1, atol=1e-6)


def test_anomaly_split(rng):
    X = [rng.normal(size=(10, 1)) for _ in range(20)]
    y = np.array(["n"] * 14 + ["x"] * 6)
    ds = make_anomaly_split(X, y, X, y, val_fraction=0.5)
    assert ds.normal_class == "n"
    assert len(ds.X_train) == 7 and len(ds.X_val) == 13
    assert ds.y_val.sum() == 6 and ds.y_test.sum() == 6


def test_windows_to_labels():
    ts = np.array(["2020-01-01 00:00:00", "2020-01-01 01:00:00", "2020-01-01 02:00:00"])
    labels = windows_to_labels(ts, [["2020-01-01 00:30:00", "2020-01-01 01:30:00"]])
    assert list(labels) == [0, 1, 0]


def test_normal_train_segments_exclude_anomalies():
    from reservoir.data import AnomalyStream

    labels = np.zeros(300, dtype=int)
    labels[100:120] = 1  # anomaly inside the training period
    labels[250:260] = 1
    values = np.arange(300.0)[:, None]
    s = AnomalyStream(values, labels, np.arange(300), train_end=200, val_end=250)
    segs = s.normal_train_segments(min_length=50)
    assert [len(x) for x in segs] == [100, 80]
    assert all(labels[int(x[0, 0]) : int(x[-1, 0]) + 1].sum() == 0 for x in segs)
