"""MVS19 validation benchmark: gradient_based vs uniform row sampling.

Compares XGBoost's ``sampling_method="gradient_based"`` (MVS-family,
per-row score sqrt(g^2 + lambda*h^2), lambda fixed at 0.1 in the
pre-change library) against ``sampling_method="uniform"`` under the
MVS19 protocol point: subsample=0.8, tree_method="hist".

Protocol (fixed):
  - stratified 80/20 train/test split, split seed fixed per repeat
  - 5 training seeds per dataset per method (default 1994,7,42,101,2027)
  - params: max_depth=6, eta=0.1, n_estimators=100, nthread=2,
    objective="binary:logistic", eval_metric="auc"
  - metric: ROC-AUC on the held-out test split (sklearn roc_auc_score)
  - win/loss/tie per dataset on mean AUC, tie if |delta| < 1e-4

Datasets are fetched from OpenML by id (sklearn fetch_openml) and
cached under --data-home. Categorical features are one-hot encoded
(pandas get_dummies); missing feature values are median-imputed.

Usage:
    python mvs_benchmark.py --out results/mvs19_subset_results
    python mvs_benchmark.py --datasets adult,spambase --out /tmp/smoke
    python mvs_benchmark.py --extra-params '{"mvs_lambda": 0.5}' ...

--extra-params is merged verbatim into the training params dict. The
current (pre-change) library rejects unknown params, so pass it only
with a library that knows the named parameter (e.g. a future tunable
mvs_lambda build).
"""

# pylint: disable=too-many-arguments, too-many-positional-arguments, too-many-locals

from __future__ import annotations

import argparse
import json
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# name -> (openml_id, binarize description or None)
DATASETS = {
    "adult": (1590, None),
    "bank-marketing": (1461, None),
    "spambase": (44, None),
    "phoneme": (1489, None),
    "electricity": (151, None),
    "diabetes": (37, None),
    "sonar": (40, None),
    "ionosphere": (59, None),
    "kr-vs-kp": (3, None),
    "mushroom": (24, "label binarized: edible=0, poisonous=1"),
    "churn": (40701, None),
    "satimage": (182, "binarized: class 4 vs rest"),
    "covtype": (150, "binarized: class 2 vs rest; rows capped at 60000 (seed 0)"),
}
COVTYPE_CAP = 60000
DEFAULT_SEEDS = [1994, 7, 42, 101, 2027]


def load_dataset(name: str, data_home: str):
    """Return (X float ndarray, y int ndarray, meta dict)."""
    oid, note = DATASETS[name]
    bunch = fetch_openml(data_id=oid, as_frame=True, data_home=data_home)
    df = bunch.frame.copy()
    target_col = bunch.target_names[0] if bunch.target_names else df.columns[-1]
    y_raw = df[target_col]
    X_df = df.drop(columns=[target_col])
    df = df.dropna(subset=[target_col])
    y_raw = df[target_col]
    X_df = df.drop(columns=[target_col])

    if name == "satimage":
        y = (pd.to_numeric(y_raw, errors="coerce") == 4).astype(int).to_numpy()
    elif name == "covtype":
        y = (pd.to_numeric(y_raw, errors="coerce") == 2).astype(int).to_numpy()
        if len(y) > COVTYPE_CAP:
            rng = np.random.RandomState(0)
            idx = rng.choice(len(y), COVTYPE_CAP, replace=False)
            idx.sort()
            X_df = X_df.iloc[idx]
            y = y[idx]
    elif name == "mushroom":
        vals = sorted(y_raw.astype(str).unique())
        mapping = {v: i for i, v in enumerate(vals)}
        # 'e' (edible) sorts before 'p' (poisonous) -> e=0, p=1
        y = y_raw.astype(str).map(mapping).to_numpy(dtype=int)
    else:
        vals = sorted(y_raw.astype(str).unique())
        if len(vals) != 2:
            raise ValueError(f"{name}: expected 2 classes, got {vals}")
        mapping = {vals[0]: 0, vals[1]: 1}
        y = y_raw.astype(str).map(mapping).to_numpy(dtype=int)

    X_df = pd.get_dummies(X_df, dummy_na=False)
    X_df = X_df.apply(pd.to_numeric, errors="coerce")
    med = X_df.median(numeric_only=True)
    imputed = bool(X_df.isna().any().any())
    X_df = X_df.fillna(med).fillna(0.0)
    X = X_df.to_numpy(dtype=np.float32)
    meta = {
        "openml_id": oid,
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "binarize": note,
        "median_imputed": imputed,
        "preprocessing": (
            "pandas get_dummies one-hot; numeric coercion; median imputation"
        ),
    }
    return X, y, meta


def _run_dataset(name, X, y, meta, seeds, extra, args, rows, summary_ds):
    import xgboost as xgb

    per_method = {"uniform": [], "gradient_based": []}
    times = {"uniform": 0.0, "gradient_based": 0.0}
    for seed in seeds:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )
        for method in ("uniform", "gradient_based"):
            params = {
                "objective": "binary:logistic",
                "max_depth": 6,
                "eta": 0.1,
                "tree_method": "hist",
                "subsample": args.subsample,
                "sampling_method": method,
                "eval_metric": "auc",
                "nthread": 2,
                "seed": seed,
            }
            params.update(extra)
            t0 = time.time()
            model = xgb.XGBClassifier(n_estimators=100, **params)
            model.fit(Xtr, ytr)
            times[method] += time.time() - t0
            auc = float(roc_auc_score(yte, model.predict_proba(Xte)[:, 1]))
            per_method[method].append(auc)
            rows.append(
                {
                    "dataset": name,
                    "method": method,
                    "seed": seed,
                    "auc": auc,
                    "meta_openml_id": meta["openml_id"],
                }
            )
    mu = float(np.mean(per_method["uniform"]))
    mg = float(np.mean(per_method["gradient_based"]))
    delta = mg - mu
    outcome = "tie" if abs(delta) < 1e-4 else ("win" if delta > 0 else "loss")
    summary_ds[name] = {
        **meta,
        "mean_auc_uniform": mu,
        "mean_auc_gradient_based": mg,
        "delta": delta,
        "outcome_gradient_based": outcome,
        "wall_seconds_uniform": times["uniform"],
        "wall_seconds_gradient_based": times["gradient_based"],
    }
    print(
        f"[done] {name}: uniform={mu:.5f} grad={mg:.5f} delta={delta:+.5f} ({outcome})",
        flush=True,
    )


def run(args) -> dict:
    """Run the benchmark over the requested datasets; return the summary."""
    import xgboost as xgb

    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else DEFAULT_SEEDS
    extra = json.loads(args.extra_params) if args.extra_params else {}
    rows, summary_ds, failures = [], {}, []

    for name in args.datasets.split(","):
        name = name.strip()
        try:
            X, y, meta = load_dataset(name, args.data_home)
        except Exception:  # pylint: disable=broad-exception-caught
            try:
                X, y, meta = load_dataset(name, args.data_home)
            except Exception as exc2:  # pylint: disable=broad-exception-caught
                failures.append(
                    {
                        "dataset": name,
                        "error": f"{type(exc2).__name__}: {exc2}",
                        "traceback": traceback.format_exc(),
                    }
                )
                print(f"[FAIL] {name}: {exc2}", flush=True)
                continue
        print(f"[data] {name}: {meta['n_rows']}x{meta['n_features']}", flush=True)
        try:
            _run_dataset(name, X, y, meta, seeds, extra, args, rows, summary_ds)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            failures.append(
                {
                    "dataset": name,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"[FAIL] {name} (training): {exc}", flush=True)
            continue

    deltas = [v["delta"] for v in summary_ds.values()]
    summary = {
        "protocol": {
            "subsample": args.subsample,
            "tree_method": "hist",
            "max_depth": 6,
            "eta": 0.1,
            "n_estimators": 100,
            "nthread": 2,
            "seeds": seeds,
            "extra_params": extra,
            "xgboost_version": xgb.__version__,
        },
        "n_datasets_run": len(summary_ds),
        "wins": sum(
            1 for v in summary_ds.values() if v["outcome_gradient_based"] == "win"
        ),
        "losses": sum(
            1 for v in summary_ds.values() if v["outcome_gradient_based"] == "loss"
        ),
        "ties": sum(
            1 for v in summary_ds.values() if v["outcome_gradient_based"] == "tie"
        ),
        "mean_delta_roc_auc_points": float(np.mean(deltas)) if deltas else None,
        "datasets": summary_ds,
        "failures": failures,
    }
    pd.DataFrame(rows).to_csv(args.out + ".csv", index=False)
    with open(args.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "n_datasets_run",
                    "wins",
                    "losses",
                    "ties",
                    "mean_delta_roc_auc_points",
                )
            },
            indent=2,
        )
    )
    return summary


def main():
    """Parse CLI arguments and run the benchmark."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--seeds", default=None, help="comma-separated training seeds")
    ap.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="if set, use the first N default seeds",
    )
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument(
        "--extra-params", default=None, help="JSON dict merged into training params"
    )
    ap.add_argument(
        "--data-home", default=None, help="sklearn data_home (OpenML cache)"
    )
    ap.add_argument("--out", required=True, help="output prefix (.csv/.json appended)")
    args = ap.parse_args()
    if args.repeats is not None and not args.seeds:
        args.seeds = ",".join(str(s) for s in DEFAULT_SEEDS[: args.repeats])
    run(args)


if __name__ == "__main__":
    main()
