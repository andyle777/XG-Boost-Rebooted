<img src="https://xgboost.ai/images/logo/xgboost-logo-trimmed.png" width=200/> eXtreme Gradient Boosting
===========

[![XGBoost-CI](https://github.com/dmlc/xgboost/workflows/XGBoost%20CI/badge.svg?branch=master)](https://github.com/dmlc/xgboost/actions)
[![Documentation Status](https://readthedocs.org/projects/xgboost/badge/?version=latest)](https://xgboost.readthedocs.io)
[![GitHub license](https://dmlc.github.io/img/apache2.svg)](./LICENSE)
[![CRAN Status Badge](https://www.r-pkg.org/badges/version/xgboost)](https://cran.r-project.org/web/packages/xgboost)
[![PyPI version](https://badge.fury.io/py/xgboost.svg)](https://pypi.python.org/pypi/xgboost/)
[![Conda version](https://img.shields.io/conda/vn/conda-forge/py-xgboost.svg)](https://anaconda.org/conda-forge/py-xgboost)
[![Optuna](https://img.shields.io/badge/Optuna-integrated-blue)](https://optuna.org)
[![Twitter](https://img.shields.io/badge/@XGBoostProject--_.svg?style=social&logo=twitter)](https://twitter.com/XGBoostProject)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/dmlc/xgboost/badge)](https://api.securityscorecards.dev/projects/github.com/dmlc/xgboost)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/comet-ml/comet-examples/blob/master/integrations/model-training/xgboost/notebooks/how_to_use_comet_with_xgboost_tutorial.ipynb)

[Blog](https://xgboost.ai/blog) |
[Documentation](https://xgboost.readthedocs.io) |
[Resources](demo/README.md) |
[Contributors](CONTRIBUTORS.md) |
[Release Notes](https://xgboost.readthedocs.io/en/latest/changes/index.html)

## This fork — XG-Boost-Rebooted

**CI maintenance (28 Dec 2026):** the [fork Python suite](https://github.com/andyle777/XG-Boost-Rebooted/actions/runs/52175764684) succeeded at `2af64896`. The Windows ARM64 wheel build reached artifact publication but [the upstream S3 upload failed](https://github.com/andyle777/XG-Boost-Rebooted/actions/runs/52175764654) for lack of upstream credentials. This maintenance change restricts those upstream-only S3 uploads to `dmlc/xgboost`; the local GitHub artifact and downstream wheel test remain intact. Full matrix verification is pending.

Fork of [dmlc/xgboost](https://github.com/dmlc/xgboost). **All credit for XGBoost itself belongs to its original creators**: the DMLC community and the contributors in [CONTRIBUTORS.md](CONTRIBUTORS.md), founded on Tianqi Chen and Carlos Guestrin's *XGBoost: A Scalable Tree Boosting System* (KDD 2016). Apache-2.0; the LICENSE is unchanged. This fork's delta is small, tested, and listed in full:

- **`python-package/xgboost/callback.py`** — `TrainingCheckPoint(directory=...)` failed when the checkpoint directory did not exist yet; `before_training` now creates it. Test: `test_check_point_creates_directory`.
- **`python-package/xgboost/training.py`** — `xgboost.cv` crashed when given a user-supplied scikit-learn splitter; `mknfold` now handles real splitters.
- **`python-package/xgboost/sklearn.py`** — `predict_proba` assumed at least two classes; `_cls_predict_proba` now handles the single-class case. Test: `test_predict_proba_single_class`.
- **`.github/workflows/fork-python-tests.yml`** — a fork Python CI workflow running the affected test files (`test_callback.py`, `test_basic.py`, `test_with_sklearn.py`, `test_updaters.py`, `test_survival.py`).

**Inspiration and research direction:** the sampling literature surveyed for this fork — CatBoost's ordered boosting (Prokhorenkova et al., 2018) and Minimal Variance Sampling (Ibragimov & Gusev, NeurIPS 2019), which a 153-dataset comparison found ahead of GOSS (97 wins vs 55 head-to-head, +0.12% mean ROC-AUC at 80% sampling). One correction to this fork's own earlier research register, found on re-inspection (27 Dec 2026): gradient-based sampling in the MVS family is **already implemented upstream** and inherited by this fork — `sampling_method="gradient_based"` (selection probability proportional to √(g² + λh²), λ = 0.1 fixed in `src/tree/hist/sampler.h`), supported on CPU and GPU for `tree_method="hist"` since XGBoost 3.2 (and it also runs under `approx`, which shares the CPU sampler; `exact`/`colmaker` rejects it with an explicit check). This fork now makes λ tunable via the ``mvs_lambda`` training parameter (default 0.1, which is exactly the upstream behaviour — models trained at the default are bit-identical to upstream). Setting ``mvs_lambda = 0`` drops the hessian term, so the per-row score is the gradient magnitude only; negative values are rejected. ``mvs_lambda`` only takes effect when ``sampling_method="gradient_based"``. A λ sweep and a validation benchmark accompany this change. The fork still adds no MVS variant of its own and no extension to other tree methods.

### Results (27 Dec 2026)

**Validation benchmark.** `gradient_based` vs `uniform` sampling was run on 13 real datasets (a subset of the 153 datasets in the MVS19 comparison), under this protocol: subsample=0.8, `tree_method="hist"`, max_depth=6, eta=0.1, 100 trees, nthread=2, 5 seeds (1994, 7, 42, 101, 2027), stratified 80/20 split. Result: **2 wins / 8 losses / 3 ties for `gradient_based`, mean delta −0.00153 ROC-AUC points**. The register's +0.12% mean ROC-AUC (153 datasets, CatBoost-side) was **not** reproduced on this subset. The full 153-dataset run remains outstanding; it needs the 153 OpenML ids added to the harness table, the data pre-fetched, and roughly an hour of compute at the measured mix.

**`mvs_lambda` sweep.** Same protocol and datasets, `gradient_based` at each λ vs the `uniform` control (the uniform column was identical across all five runs):

| λ | mean ROC-AUC (gradient_based) | W/L/T vs uniform | mean delta (ROC-AUC points) |
|---|---|---|---|
| 0 | 0.94179 | 3/8/2 | −0.00125 |
| 0.01 | 0.94178 | 3/8/2 | −0.00126 |
| 0.1 | 0.94151 | 2/8/3 | −0.00153 |
| 0.5 | 0.94093 | 2/9/2 | −0.00211 |
| 1.0 | 0.94098 | 3/8/2 | −0.00206 |

Read: λ shows no meaningful sensitivity on this subset — every λ is slightly negative vs uniform, and the spread across λ (about 0.0009 ROC-AUC points in mean delta) is small; if anything, larger λ trends marginally worse. The λ=0.1 column reproduces the validation benchmark's `gradient_based` column exactly, as expected from the bit-exactness of the default.

The harness and the full result files (per-dataset, per-seed) are in [`benchmarks/`](benchmarks/).

XGBoost is an optimized distributed gradient boosting library designed to be highly ***efficient***, ***flexible*** and ***portable***.
It implements machine learning algorithms under the [Gradient Boosting](https://en.wikipedia.org/wiki/Gradient_boosting) framework.
XGBoost provides a parallel tree boosting (also known as GBDT, GBM) that solve many data science problems in a fast and accurate way.
The same code runs on major distributed environment (Kubernetes, Hadoop, SGE, Dask, Spark, PySpark) and can solve problems beyond billions of examples.

License
-------
© Contributors, 2021. Licensed under an [Apache-2](https://github.com/dmlc/xgboost/blob/master/LICENSE) license.

Contribute to XGBoost
---------------------
XGBoost has been developed and used by a group of active community members. Your help is very valuable to make the package better for everyone.
Check out the [contributor documentation](https://xgboost.readthedocs.io/en/latest/contrib/index.html).

Reference
---------
- Tianqi Chen and Carlos Guestrin. [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754). In 22nd SIGKDD Conference on Knowledge Discovery and Data Mining, 2016
- XGBoost originates from research project at University of Washington.

Sponsors
--------
Become a sponsor and get a logo here. See details at [Sponsoring the XGBoost Project](https://xgboost.ai/sponsors). The funds are used to defray the cost of continuous integration and testing infrastructure (https://xgboost-ci.net).

## Open Source Collective sponsors
[![Backers on Open Collective](https://opencollective.com/xgboost/backers/badge.svg)](#backers) [![Sponsors on Open Collective](https://opencollective.com/xgboost/sponsors/badge.svg)](#sponsors)

### Sponsors
[[Become a sponsor](https://opencollective.com/xgboost#sponsor)]

<a href="https://www.nvidia.com/en-us/" target="_blank"><img src="https://raw.githubusercontent.com/xgboost-ai/xgboost-ai.github.io/master/images/sponsors/nvidia.jpg" alt="NVIDIA" width="72" height="72"></a>
<a href="https://www.comet.com/site/?utm_source=xgboost&utm_medium=github&utm_content=readme" target="_blank"><img src="https://cdn.comet.ml/img/notebook_logo.png" height="72"></a>
<a href="https://opencollective.com/tomislav1" target="_blank"><img src="https://images.opencollective.com/tomislav1/avatar/256.png" height="72"></a>
<a href="https://databento.com/?utm_source=xgboost&utm_medium=sponsor&utm_content=display"><img src="https://raw.githubusercontent.com/xgboost-ai/xgboost-ai.github.io/refs/heads/master/images/sponsors/databento.png" height="72"></a>
<a href="https://www.intel.com/" target="_blank"><img src="https://images.opencollective.com/intel-corporation/2fa85c1/logo/256.png" width="72" height="72"></a>

### Backers
[[Become a backer](https://opencollective.com/xgboost#backer)]

<a href="https://opencollective.com/xgboost#backers" target="_blank"><img src="https://opencollective.com/xgboost/backers.svg?width=890"></a>
