# MVS19 validation benchmark — gradient_based vs uniform sampling

Validates this fork's inherited `sampling_method="gradient_based"`
(MVS-family sampling, per-row score √(g² + λh²), λ = 0.1 fixed in the
pre-change library) against `sampling_method="uniform"` on this fork's
own tree. The reference numbers (153 datasets at 80% sampling, 97 wins
vs 55, +0.12% mean ROC-AUC) come from the MVS19 register on the CatBoost
side; they had never been validated here. This benchmark is the check.

## Protocol (fixed)

| Setting | Value |
|---|---|
| Comparison | `sampling_method` = `gradient_based` vs `uniform`, all else identical |
| subsample | 0.8 (the MVS19 80% point) |
| tree_method | `hist` (gradient_based is CHECK-rejected under `exact`) |
| objective / eval | `binary:logistic` / `auc` |
| max_depth, eta, n_estimators | 6, 0.1, 100 |
| nthread | 2 |
| Split | stratified 80/20 train/test, split seed = training seed |
| Repeats | 5 seeds per dataset per method: 1994, 7, 42, 101, 2027 |
| Metric | ROC-AUC on held-out test split (`roc_auc_score`) |
| Win/loss/tie | on per-dataset mean AUC; tie if \|Δ\| < 1e-4 |

Wall-clock is recorded per method but is **indicative only** — the
benchmark VM is throttled and shared.

## Datasets (subset run)

Binary tabular classification, real data, fetched from OpenML by id
(`sklearn.datasets.fetch_openml`, cached under the sklearn data_home):

adult (1590), bank-marketing (1461), spambase (44), phoneme (1489),
electricity (151), diabetes (37), sonar (40), ionosphere (59),
kr-vs-kp (3), mushroom (24), churn (40701), satimage (182),
covtype (150).

Binarizations: mushroom — edible=0 / poisonous=1; satimage — class 4
vs rest; covtype — class 2 vs rest, rows capped at 60,000 via a
fixed-seed (0) subsample. All other datasets are natively binary; the
alphabetically first class label maps to 0.

Preprocessing: rows with a missing target are dropped; categorical
features are one-hot encoded (`pandas.get_dummies`); features are
coerced to numeric and median-imputed where missing (the JSON summary
records per dataset whether imputation occurred).

Every attempted dataset is reported — run or failed, with the error —
in the JSON summary's `failures` list. The headline n is the number of
datasets actually run.

## Running

```bash
PYTHONPATH=<python-package> python benchmarks/mvs_benchmark.py \
    --data-home <cache-dir> \
    --out benchmarks/results/mvs19_subset_results
```

Options: `--datasets a,b,c`, `--seeds 1,2,3`, `--repeats N`,
`--subsample 0.8`, `--extra-params '{"mvs_lambda": 0.5}'` (JSON merged
verbatim into the training params — for a future library that knows
the parameter, e.g. a tunable-λ sweep; the pre-change library rejects
unknown params).

Outputs: `<out>.csv` (one row per dataset × method × seed) and
`<out>.json` (per-dataset means, deltas, W/L/T, overall totals,
failures, protocol record).

## The full 153-dataset MVS19 run

What it needs:

1. **The dataset list.** The 153 OpenML dataset ids of the original
   MVS19 suite, added to `DATASETS` in `mvs_benchmark.py` (with any
   binarization for multi-class sets stated the same way as satimage /
   covtype here). Nothing else in the harness changes.
2. **Compute.** Measured on the subset run (per-dataset wall times in
   `results/mvs19_subset_results.json`): 79.1 s total for 13 datasets ×
   10 fits (5 seeds × 2 methods) at nthread=2 on this throttled VM —
   mean ≈ 6.1 s per dataset, range 0.9 s (diabetes) to 23.1 s (covtype,
   60,000 rows). Scaling is roughly rows × features, so the full-153
   cost depends on the size mix: at the subset mean it is ≈ 16 minutes;
   budget up to ~1 hour if the 153-set skews toward large datasets.
   Keep nthread=2 for comparability with the subset numbers.
3. **Cache.** Pre-fetch all 153 datasets once into a shared
   `--data-home` so a network failure mid-run cannot silently shrink n.
