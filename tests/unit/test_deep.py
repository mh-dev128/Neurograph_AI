import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from neurograph.models.deep import SequenceForecaster


def _data(n=260, f=4, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, f)), index=pd.RangeIndex(n))
    y = pd.Series(0.5 * X.iloc[:, 0].to_numpy() * 0.01 + 0.005 * rng.standard_normal(n), index=X.index)
    return X, y


@pytest.mark.parametrize("arch", ["lstm", "transformer"])
def test_deep_model_fits_and_predicts_finite_values(arch):
    X, y = _data()
    m = SequenceForecaster("t", arch, seq_len=10, hidden=8, max_epochs=3, patience=2, seed=1)
    m.fit(X.iloc[:200], y.iloc[:200])
    m.attach_history(X)
    pred = m.predict(X.iloc[200:230])
    assert pred.shape == (30,) and np.all(np.isfinite(pred))
    assert m.best_epoch_ is not None


def test_predictions_do_not_read_future_rows():
    X, y = _data()
    m = SequenceForecaster("t", "lstm", seq_len=10, hidden=8, max_epochs=2, patience=2, seed=2)
    m.fit(X.iloc[:200], y.iloc[:200])
    m.attach_history(X)
    base = m.predict(X.iloc[200:210])
    perturbed = X.copy()
    perturbed.iloc[210:] *= 100.0  # change only rows after the last prediction row
    m.attach_history(perturbed)
    np.testing.assert_allclose(base, m.predict(X.iloc[200:210]), rtol=1e-6, atol=1e-9)


def test_same_seed_gives_same_predictions():
    X, y = _data()
    outs = []
    for _ in range(2):
        m = SequenceForecaster("t", "transformer", seq_len=8, hidden=8, max_epochs=2,
                               patience=2, seed=7).fit(X.iloc[:180], y.iloc[:180])
        m.attach_history(X)
        outs.append(m.predict(X.iloc[180:190]))
    np.testing.assert_allclose(outs[0], outs[1], rtol=1e-5, atol=1e-8)


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        SequenceForecaster("x", "gru")
    X, y = _data(n=30)
    with pytest.raises(ValueError):
        SequenceForecaster("x", "lstm", seq_len=20).fit(X, y)
    with pytest.raises(RuntimeError):
        SequenceForecaster("x", "lstm").predict(X)
