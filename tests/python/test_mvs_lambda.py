"""Tests for the fork's tunable MVS lambda (``mvs_lambda``) parameter."""

import json

import numpy as np
import pytest

import xgboost as xgb


def _make_data(n_samples=2000, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, 10).astype(np.float32)
    logits = X[:, 0] * 1.5 + X[:, 1] * -1.0 + rng.randn(n_samples) * 0.5
    y = (logits > 0).astype(np.int32)
    return xgb.DMatrix(X, label=y)


BASE_PARAMS = {
    "objective": "binary:logistic",
    "max_depth": 4,
    "eta": 0.3,
    "subsample": 0.8,
    "sampling_method": "gradient_based",
    "tree_method": "hist",
    "seed": 1994,
    "nthread": 4,
}


def test_config_round_trip_default():
    dtrain = _make_data()
    bst = xgb.train(BASE_PARAMS, dtrain, num_boost_round=4)
    config = json.loads(bst.save_config())
    learner_params = config["learner"]["generic_param"]
    # generic_param may or may not hold it; check whole config text as fallback
    raw = bst.save_config()
    assert "mvs_lambda" in raw

    # Extract the value wherever it lives in the config tree.
    def find(obj, key):
        if isinstance(obj, dict):
            if key in obj:
                return obj[key]
            for v in obj.values():
                r = find(v, key)
                if r is not None:
                    return r
        elif isinstance(obj, list):
            for v in obj:
                r = find(v, key)
                if r is not None:
                    return r
        return None

    value = find(config, "mvs_lambda")
    assert value is not None
    assert float(value) == pytest.approx(0.1)


def test_config_round_trip_explicit():
    dtrain = _make_data()
    params = dict(BASE_PARAMS, mvs_lambda=0.5)
    bst = xgb.train(params, dtrain, num_boost_round=4)
    config = json.loads(bst.save_config())

    def find(obj, key):
        if isinstance(obj, dict):
            if key in obj:
                return obj[key]
            for v in obj.values():
                r = find(v, key)
                if r is not None:
                    return r
        elif isinstance(obj, list):
            for v in obj:
                r = find(v, key)
                if r is not None:
                    return r
        return None

    assert float(find(config, "mvs_lambda")) == pytest.approx(0.5)


def test_negative_mvs_lambda_raises():
    dtrain = _make_data()
    params = dict(BASE_PARAMS, mvs_lambda=-0.5)
    with pytest.raises(xgb.core.XGBoostError):
        xgb.train(params, dtrain, num_boost_round=2)


def test_lambda_zero_trains():
    dtrain = _make_data()
    params = dict(BASE_PARAMS, mvs_lambda=0.0)
    bst = xgb.train(params, dtrain, num_boost_round=6)
    preds = bst.predict(dtrain)
    assert preds.shape[0] == dtrain.num_row()
    assert np.all(np.isfinite(preds))


def test_lambda_matters():
    dtrain = _make_data()
    bst0 = xgb.train(dict(BASE_PARAMS, mvs_lambda=0.0), dtrain, num_boost_round=12)
    bst1 = xgb.train(dict(BASE_PARAMS, mvs_lambda=1.0), dtrain, num_boost_round=12)
    p0 = bst0.predict(dtrain)
    p1 = bst1.predict(dtrain)
    assert not np.allclose(p0, p1)


def test_determinism():
    dtrain = _make_data()
    params = dict(BASE_PARAMS, mvs_lambda=0.3)
    a = xgb.train(params, dtrain, num_boost_round=8).predict(dtrain)
    b = xgb.train(params, dtrain, num_boost_round=8).predict(dtrain)
    np.testing.assert_array_equal(a, b)
