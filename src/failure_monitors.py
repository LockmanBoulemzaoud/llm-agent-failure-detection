"""Failure-monitor utilities shared by notebooks 04 and 05.

The module holds reusable, deterministic building blocks only:

* explicit predictor allowlists and the forbidden-metadata check;
* preprocessing transformers that are fitted inside training data;
* supervised classifiers and success-only novelty detectors behind one interface,
  ``FailureMonitor.fit(X, y)`` / ``FailureMonitor.failure_score(X)``;
* hyperparameter search spaces and fixed reference configurations;
* group-aware fold construction;
* threshold calibration at a nominal false-positive rate;
* weighted AUROC / average precision and the paired, fold-aware group bootstrap.

Conventions
-----------
* Target: ``failure = 1`` for a failed trajectory, ``0`` for a success.
* Every score is oriented so that a **higher score means a greater failure risk**.
* Novelty detectors fit their whole pipeline (degenerate-column filter, imputer, scaler,
  density or boundary estimator) on the successful training rows only.

Experimental orchestration, mathematical exposition and interpretation live in the notebooks.

Changes in 1.1.0 (notebook 04 revision)
--------------------------------------
* ``fit_and_score`` and ``inner_evaluate`` report whether every returned score (and
  probability) is finite, so numerical warnings are classified from the actual outputs of
  every inner and outer fit. A non-finite inner validation score makes the candidate
  ineligible (status ``"non-finite scores"``) instead of entering the selection.
* Timing: both elapsed time (``time.perf_counter``) and process CPU time
  (``time.process_time``) are recorded; v1.0.0 recorded elapsed time only.
* Docstrings of ``bootstrap_p_value`` and ``holm_adjust`` state their limitations.
"""
from __future__ import annotations

import hashlib
import math
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.covariance import LedoitWolf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import ParameterGrid, ParameterSampler, StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, OneClassSVM
from sklearn.tree import DecisionTreeClassifier

__version__ = "1.1.0"

SEED = 42
KEY = ("environment", "episode_id")

# Identifiers, outcomes and design variables that must never enter a predictive matrix.
FORBIDDEN_PREDICTORS = frozenset({
    "failure", "success", "reward", "won", "done", "timed_out", "protocol_valid",
    "episode_id", "task_id", "group_id", "trajectory_hash", "prefix_hash", "eligible_B",
    "environment", "benchmark", "model", "task_type", "split", "partition", "run",
    "attempt", "harness", "max_steps", "eventual_length",
})


def assert_allowlist(features, available=None):
    """Raise if an allowlist is empty, duplicated, forbidden or not available."""
    features = list(features)
    if not features:
        raise ValueError("empty feature allowlist")
    if len(set(features)) != len(features):
        raise ValueError("duplicated predictor in allowlist")
    forbidden = sorted(set(features) & FORBIDDEN_PREDICTORS)
    if forbidden:
        raise ValueError(f"forbidden predictors in allowlist: {forbidden}")
    if available is not None:
        missing = sorted(set(features) - set(available))
        if missing:
            raise ValueError(f"predictors not available: {missing}")
    return features


# ----------------------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------------------
class DropDegenerate(BaseEstimator, TransformerMixin):
    """Drop predictors that are entirely missing or constant in the training rows.

    A predictor with a single observed value (with or without missing entries) is constant
    after median imputation and is dropped; its missingness pattern, if informative, is
    handled separately by :class:`MissingIndicators`.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        observed = ~np.isnan(X)
        n_observed = observed.sum(axis=0)
        low = np.where(observed, X, np.inf).min(axis=0)
        high = np.where(observed, X, -np.inf).max(axis=0)
        self.all_missing_ = n_observed == 0
        self.constant_ = (n_observed > 0) & (low == high)
        self.keep_ = ~(self.all_missing_ | self.constant_)
        self.n_features_in_ = X.shape[1]
        if not self.keep_.any():
            raise ValueError("no non-degenerate predictor in the training rows")
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("column count differs from fit")
        return X[:, self.keep_]


class MissingIndicators(BaseEstimator, TransformerMixin):
    """Binary indicators for predictors whose missingness varies in the training rows."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        rate = np.isnan(X).mean(axis=0)
        self.columns_ = np.flatnonzero((rate > 0) & (rate < 1))
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.isnan(X[:, self.columns_]).astype(float)


MISSING_STRATEGIES = ("median", "median+indicators", "indicators-only")


def make_preprocessor(scale, missing="median"):
    """Training-fitted preprocessing: degenerate filter, median imputation, optional scaling.

    ``missing`` selects median imputation (default), median imputation plus missingness
    indicators, or the indicators alone (a diagnostic of how much the missingness pattern
    discriminates by itself).
    """
    if missing == "median":
        steps = [("drop", DropDegenerate()), ("impute", SimpleImputer(strategy="median"))]
    elif missing == "median+indicators":
        values = Pipeline([("drop", DropDegenerate()), ("impute", SimpleImputer(strategy="median"))])
        steps = [("features", FeatureUnion([("values", values), ("indicators", MissingIndicators())]))]
    elif missing == "indicators-only":
        steps = [("indicators", MissingIndicators())]
    else:
        raise ValueError(f"unknown missingness strategy {missing!r}")
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def retained_feature_names(prep, names):
    """Names of the columns produced by a fitted preprocessor."""
    names = np.asarray(names, dtype=object)
    first = prep.steps[0][1]
    if isinstance(first, DropDegenerate):
        return list(names[first.keep_])
    if isinstance(first, MissingIndicators):
        return [f"missing:{n}" for n in names[first.columns_]]
    union = dict(first.transformer_list)
    drop = union["values"].named_steps["drop"]
    indicators = union["indicators"]
    return list(names[drop.keep_]) + [f"missing:{n}" for n in names[indicators.columns_]]


# ----------------------------------------------------------------------------------------
# Novelty estimators (fitted on successful trajectories only)
# ----------------------------------------------------------------------------------------
class MahalanobisLW:
    """Squared Mahalanobis distance to the success distribution, Ledoit-Wolf covariance."""

    def fit(self, Z):
        self.covariance_ = LedoitWolf().fit(Z)
        self.shrinkage_ = float(self.covariance_.shrinkage_)
        return self

    def score(self, Z):
        return self.covariance_.mahalanobis(Z)          # (x - mu)' Sigma^-1 (x - mu)


GMM_COMPONENTS = (1, 2, 3, 5, 8)
GMM_COVARIANCE_TYPES = ("diag", "full")
GMM_REG_COVAR = 1e-3        # added to covariance diagonals of standardized features
GMM_N_INIT = 3
GMM_MAX_ITER = 500


def make_gmm(n_components, covariance_type, seed=SEED):
    return GaussianMixture(n_components=n_components, covariance_type=covariance_type,
                           reg_covar=GMM_REG_COVAR, n_init=GMM_N_INIT, max_iter=GMM_MAX_ITER,
                           init_params="kmeans", random_state=seed)


class GMMDetector:
    """Gaussian mixture density of successes with fixed complexity; score = -log p(x)."""

    def __init__(self, n_components, covariance_type, seed=SEED):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.seed = seed

    def fit(self, Z):
        self.model_ = make_gmm(self.n_components, self.covariance_type, self.seed).fit(Z)
        self.converged_ = bool(self.model_.converged_)
        return self

    def score(self, Z):
        return -self.model_.score_samples(Z)


class GMMBIC:
    """Gaussian mixture whose complexity is selected by BIC on the training successes.

    Every candidate is fitted to the same rows and representation, so BIC values are
    comparable. Ties keep the first candidate in the fixed iteration order.
    """

    def __init__(self, components=GMM_COMPONENTS, covariance_types=GMM_COVARIANCE_TYPES, seed=SEED):
        self.components = tuple(components)
        self.covariance_types = tuple(covariance_types)
        self.seed = seed

    def fit(self, Z):
        rows, best, best_bic = [], None, np.inf
        for covariance_type in self.covariance_types:
            for k in self.components:
                if k > Z.shape[0]:
                    continue
                model = make_gmm(k, covariance_type, self.seed).fit(Z)
                bic = float(model.bic(Z))
                rows.append({"n_components": k, "covariance_type": covariance_type, "bic": bic,
                             "n_parameters": int(model._n_parameters()),
                             "converged": bool(model.converged_), "n_iter": int(model.n_iter_),
                             "mean_log_likelihood": float(model.score(Z))})
                if bic < best_bic:
                    best, best_bic = model, bic
        self.model_ = best
        self.bic_table_ = rows
        self.selected_ = {"n_components": best.n_components, "covariance_type": best.covariance_type}
        self.converged_ = bool(best.converged_)
        return self

    def score(self, Z):
        return -self.model_.score_samples(Z)


# ----------------------------------------------------------------------------------------
# Algorithms and the common monitor interface
# ----------------------------------------------------------------------------------------
SUPERVISED_ALGORITHMS = ("prevalence", "logistic", "tree", "lda", "shrinkage_lda",
                         "random_forest", "hist_gradient_boosting", "svm_rbf")
NOVELTY_ALGORITHMS = ("mahalanobis", "ocsvm", "gmm_bic", "gmm")
SCALE_SENSITIVE = {"logistic", "lda", "shrinkage_lda", "svm_rbf", "mahalanobis", "ocsvm",
                   "gmm_bic", "gmm"}
# Estimators whose predict_proba is a genuine (if not necessarily calibrated) probability.
PROBABILISTIC = {"prevalence", "logistic", "tree", "lda", "shrinkage_lda", "random_forest",
                 "hist_gradient_boosting"}

SCORE_DEFINITIONS = {
    "prevalence": "training failure prevalence (constant)",
    "logistic": "P(failure | x)",
    "tree": "P(failure | x), leaf failure frequency",
    "lda": "P(failure | x) under shared-covariance Gaussian classes",
    "shrinkage_lda": "P(failure | x) under shared-covariance Gaussian classes",
    "random_forest": "P(failure | x), mean leaf frequency over trees",
    "hist_gradient_boosting": "P(failure | x), sigmoid of additive score",
    "svm_rbf": "SVC decision_function (signed margin, failure side positive)",
    "mahalanobis": "squared Mahalanobis distance D^2(x) to successes",
    "ocsvm": "-decision_function (outside the success boundary is positive)",
    "gmm_bic": "-log p(x | success), BIC-selected mixture",
    "gmm": "-log p(x | success), fixed mixture",
}


def build_estimator(algorithm, params, seed=SEED):
    """Unfitted estimator for one algorithm and hyperparameter dictionary."""
    p = dict(params or {})
    if algorithm == "prevalence":
        return DummyClassifier(strategy="prior")
    if algorithm == "logistic":
        return LogisticRegression(C=p.get("C", 1.0), class_weight=p.get("class_weight"),
                                  solver="lbfgs", max_iter=5000)
    if algorithm == "tree":
        return DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                      random_state=seed)
    if algorithm == "lda":
        return LinearDiscriminantAnalysis(solver="svd")
    if algorithm == "shrinkage_lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=p["shrinkage"])
    if algorithm == "random_forest":
        return RandomForestClassifier(n_estimators=300, max_depth=p["max_depth"],
                                      min_samples_leaf=p["min_samples_leaf"],
                                      max_features=p["max_features"], class_weight=p["class_weight"],
                                      n_jobs=1, random_state=seed)
    if algorithm == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(learning_rate=p["learning_rate"],
                                              max_leaf_nodes=p["max_leaf_nodes"], max_iter=p["max_iter"],
                                              l2_regularization=p["l2_regularization"],
                                              min_samples_leaf=p["min_samples_leaf"],
                                              early_stopping=False, random_state=seed)
    if algorithm == "svm_rbf":
        return SVC(kernel="rbf", C=p["C"], gamma=p["gamma"], class_weight=p["class_weight"],
                   probability=False, cache_size=200)
    if algorithm == "mahalanobis":
        return MahalanobisLW()
    if algorithm == "ocsvm":
        return OneClassSVM(kernel="rbf", nu=p["nu"], gamma=p["gamma"], cache_size=200)
    if algorithm == "gmm_bic":
        return GMMBIC(seed=seed)
    if algorithm == "gmm":
        return GMMDetector(p["n_components"], p["covariance_type"], seed=seed)
    raise ValueError(f"unknown algorithm {algorithm!r}")


class FailureMonitor:
    """Preprocessing plus estimator under one scoring convention.

    ``fit(X, y)`` fits preprocessing and estimator on the training rows. Novelty detectors
    use the rows with ``y == 0`` only and never read the failures. ``failure_score(X)``
    returns a continuous score where higher means greater failure risk.
    """

    def __init__(self, algorithm, params=None, missing="median", feature_names=None, seed=SEED):
        if algorithm not in SUPERVISED_ALGORITHMS + NOVELTY_ALGORITHMS:
            raise ValueError(f"unknown algorithm {algorithm!r}")
        self.algorithm = algorithm
        self.params = dict(params or {})
        self.missing = missing
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.seed = seed
        self.novelty = algorithm in NOVELTY_ALGORITHMS

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        if not set(np.unique(y)) <= {0, 1}:
            raise ValueError("target must be binary 0/1")
        if self.novelty:
            train = X[y == 0]
            if train.shape[0] < 2:
                raise ValueError("fewer than two training successes")
        else:
            if np.unique(y).size < 2:
                raise ValueError("both classes are required to fit a supervised model")
            train = X
        self.prep_ = make_preprocessor(self.algorithm in SCALE_SENSITIVE, self.missing)
        Z = self.prep_.fit_transform(train)
        if Z.shape[1] == 0:
            raise ValueError("no predictor retained")
        self.estimator_ = build_estimator(self.algorithm, self.params, self.seed)
        if self.novelty:
            self.estimator_.fit(Z)
            self.n_fit_failures_ = 0
        else:
            self.estimator_.fit(Z, y)
            if list(self.estimator_.classes_) != [0, 1]:
                raise ValueError("unexpected class order")
            self.n_fit_failures_ = int(y.sum())
        self.n_fit_rows_ = int(train.shape[0])
        self.n_features_ = int(Z.shape[1])
        return self

    @property
    def has_proba(self):
        return self.algorithm in PROBABILISTIC

    def failure_score(self, X):
        Z = self.prep_.transform(np.asarray(X, dtype=float))
        a = self.algorithm
        if a == "svm_rbf":
            return self.estimator_.decision_function(Z)
        if a == "ocsvm":
            return -self.estimator_.decision_function(Z)
        if a in ("mahalanobis", "gmm_bic", "gmm"):
            return self.estimator_.score(Z)
        return self.estimator_.predict_proba(Z)[:, 1]

    def failure_proba(self, X):
        if not self.has_proba:
            raise TypeError(f"{self.algorithm} does not produce probabilities")
        Z = self.prep_.transform(np.asarray(X, dtype=float))
        return self.estimator_.predict_proba(Z)[:, 1]

    def retained_features(self):
        names = self.feature_names or [f"x{i}" for i in range(self.prep_.steps[0][1].n_features_in_)]
        return retained_feature_names(self.prep_, names)

    def diagnostics(self):
        est = self.estimator_
        out = {}
        if isinstance(est, GMMBIC):
            out.update(bic_table=est.bic_table_, selected=est.selected_, converged=est.converged_)
        elif isinstance(est, GMMDetector):
            out.update(converged=est.converged_, n_iter=int(est.model_.n_iter_))
        elif isinstance(est, MahalanobisLW):
            out.update(shrinkage=est.shrinkage_)
        elif isinstance(est, LinearDiscriminantAnalysis) and est.solver == "lsqr":
            out.update(shrinkage=est.shrinkage)
        elif isinstance(est, (SVC, OneClassSVM)):
            out.update(n_support=int(np.sum(est.n_support_)) if hasattr(est, "n_support_") else None,
                       fit_status=int(est.fit_status_))
        elif isinstance(est, LogisticRegression):
            out.update(n_iter=int(np.max(est.n_iter_)))
        elif isinstance(est, HistGradientBoostingClassifier):
            out.update(n_iter=int(est.n_iter_))
        return out


# ----------------------------------------------------------------------------------------
# Search spaces and fixed reference configurations
# ----------------------------------------------------------------------------------------
SEARCH_SPACES = {
    "logistic": {"C": [0.01, 0.1, 1, 10, 100], "class_weight": [None, "balanced"]},
    "tree": {"max_depth": [1, 2, 3, 4], "min_samples_leaf": [20, 50, 100]},
    "shrinkage_lda": {"shrinkage": ["auto", 0.1, 0.3, 0.5, 0.7, 0.9]},
    "random_forest": {"max_depth": [5, 10, None], "min_samples_leaf": [2, 5, 10],
                      "max_features": ["sqrt", 0.5], "class_weight": [None, "balanced"]},
    "hist_gradient_boosting": {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [7, 15, 31],
                               "max_iter": [100, 200], "l2_regularization": [0, 1, 10],
                               "min_samples_leaf": [10, 20, 40]},
    "svm_rbf": {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1],
                "class_weight": [None, "balanced"]},
    # Label-assisted novelty protocol (B) only: success-only fits, labeled inner selection.
    "ocsvm": {"nu": [0.01, 0.05, 0.10, 0.20], "gamma": ["scale", 0.01, 0.1]},
    "gmm": {"n_components": list(GMM_COMPONENTS), "covariance_type": list(GMM_COVARIANCE_TYPES)},
}
MAX_FULL_GRID = 12          # grids up to this size are searched exhaustively
N_RANDOM_CANDIDATES = 10    # otherwise a seeded random subset of this size


def candidate_list(algorithm, seed=SEED):
    """Deterministic candidate list: the full grid when small, else a seeded random subset."""
    space = SEARCH_SPACES[algorithm]
    grid = list(ParameterGrid(space))
    if len(grid) <= MAX_FULL_GRID:
        return grid
    return list(ParameterSampler(space, n_iter=N_RANDOM_CANDIDATES, random_state=seed))


def grid_size(algorithm):
    return len(ParameterGrid(SEARCH_SPACES[algorithm]))


# Predefined before any outer-fold evaluation (central values of each grid); used where
# nested tuning is not repeated (ablations, early detection, missingness).
FIXED_CONFIGS = {
    "logistic": {"C": 1.0, "class_weight": None},
    "random_forest": {"max_depth": None, "min_samples_leaf": 5, "max_features": "sqrt",
                      "class_weight": None},
    "hist_gradient_boosting": {"learning_rate": 0.1, "max_leaf_nodes": 15, "max_iter": 200,
                               "l2_regularization": 1.0, "min_samples_leaf": 20},
    "ocsvm": {"nu": 0.05, "gamma": "scale"},     # strict protocol A reference values
    "gmm_bic": {},                               # complexity selected by BIC (label-free)
    "mahalanobis": {},
    "lda": {},
    "prevalence": {},
}


# ----------------------------------------------------------------------------------------
# Folds
# ----------------------------------------------------------------------------------------
def stratification_labels(df, columns=("task_type", "failure")):
    """Composite stratum label; a missing task family is coded explicitly."""
    label = None
    for c in columns:
        part = df[c].astype("string").fillna("NA")
        label = part if label is None else label + "|" + part
    return label.to_numpy(dtype=object)


def group_folds(labels, groups, n_splits, seed):
    """Stratified group k-fold: fold index per row (every row of a group in the same fold).

    This is scikit-learn's ``StratifiedGroupKFold`` algorithm: groups, visited in a seeded
    random order and then stably sorted by the dispersion of their class counts, are
    assigned greedily to the fold that minimizes the mean standard deviation of the
    per-class fold shares (ties: the smaller fold). In scikit-learn 1.6.1,
    ``shuffle=True`` permutes the rows of the per-group class counts without permuting
    the group identities, so groups are assigned on the counts of other groups and the
    folds are not stratified. The shuffle is therefore implemented here on the group
    order itself.
    """
    labels = np.asarray(labels, dtype=object).astype(str)
    groups = np.asarray(groups, dtype=object).astype(str)
    _, y_inv, y_cnt = np.unique(labels, return_inverse=True, return_counts=True)
    unique_groups, g_inv = np.unique(groups, return_inverse=True)
    if unique_groups.size < n_splits:
        raise ValueError("fewer groups than folds")
    counts = np.zeros((unique_groups.size, y_cnt.size))
    np.add.at(counts, (g_inv, y_inv), 1)
    order = np.random.RandomState(seed).permutation(unique_groups.size)
    order = order[np.argsort(-counts[order].std(axis=1), kind="mergesort")]
    fold_counts = np.zeros((n_splits, y_cnt.size))
    group_fold = np.full(unique_groups.size, -1, dtype=int)
    eye = np.eye(n_splits)[:, :, None]
    for g in order:
        candidates = fold_counts[None, :, :] + eye * counts[g][None, None, :]
        evaluation = np.std(candidates / y_cnt, axis=1).mean(axis=1)
        best, best_eval, best_n = 0, np.inf, np.inf
        for i in range(n_splits):
            n_i = fold_counts[i].sum()
            if evaluation[i] < best_eval or (np.isclose(evaluation[i], best_eval) and n_i < best_n):
                best, best_eval, best_n = i, evaluation[i], n_i
        fold_counts[best] += counts[g]
        group_fold[g] = best
    return group_fold[g_inv]


def sklearn_group_folds(labels, groups, n_splits, seed, shuffle=True):
    """Folds from scikit-learn's ``StratifiedGroupKFold`` (for comparison only)."""
    labels = np.asarray(labels, dtype=object).astype(str)
    fold = np.full(labels.size, -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed if shuffle else None)
    for f, (_, test) in enumerate(splitter.split(np.zeros(labels.size), labels, np.asarray(groups))):
        fold[test] = f
    return fold


def training_side_roles(labels, groups, n_calibration_splits=5, n_inner=3, seed=SEED):
    """Split an outer-training partition into a fit portion and a group-disjoint calibration subset.

    The calibration subset is one of ``n_calibration_splits`` StratifiedGroupKFold folds
    (about 20%). The fit portion receives ``n_inner`` group-aware inner folds; calibration
    rows receive inner fold -1.
    """
    labels = np.asarray(labels, dtype=object)
    groups = np.asarray(groups, dtype=object)
    cal_fold = group_folds(labels, groups, n_calibration_splits, seed)
    role = np.where(cal_fold == 0, "calibration", "fit").astype(object)
    inner = np.full(labels.size, -1, dtype=int)
    fit = np.flatnonzero(role == "fit")
    inner[fit] = group_folds(labels[fit], groups[fit], n_inner, seed)
    return role, inner


# ----------------------------------------------------------------------------------------
# One fitting task (used by the parallel orchestration of the notebooks)
# ----------------------------------------------------------------------------------------
def fit_and_score(algorithm, params, X, y, fit_idx, score_idx=(), missing="median",
                  feature_names=None, seed=SEED, return_proba=False):
    """Fit one monitor on ``X[fit_idx]`` and score every index array of ``score_idx``.

    All warnings are recorded (never silenced): their category and message are returned
    with the timings, the number of retained predictors, estimator diagnostics and
    ``finite`` (every returned score and probability is finite). Timings are elapsed time
    (``time.perf_counter``) and CPU time of the calling process (``time.process_time``),
    for the fit and for scoring separately. An exception is reported in ``status`` instead
    of being raised, so that a long run can account for every failed fit.
    """
    out = {"status": "ok", "scores": None, "proba": None, "finite": False,
           "fit_elapsed_s": np.nan, "fit_cpu_s": np.nan, "score_elapsed_s": np.nan, "score_cpu_s": np.nan,
           "n_features": None, "retained": None, "n_fit_rows": None, "n_fit_failures": None,
           "diagnostics": {}, "warnings": []}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            t0, c0 = time.perf_counter(), time.process_time()
            monitor = FailureMonitor(algorithm, params, missing=missing, feature_names=feature_names,
                                     seed=seed).fit(X[fit_idx], y[fit_idx])
            t1, c1 = time.perf_counter(), time.process_time()
            out["scores"] = [monitor.failure_score(X[idx]) for idx in score_idx]
            if return_proba and monitor.has_proba:
                out["proba"] = [monitor.failure_proba(X[idx]) for idx in score_idx]
            t2, c2 = time.perf_counter(), time.process_time()
            out.update(fit_elapsed_s=t1 - t0, fit_cpu_s=c1 - c0, score_elapsed_s=t2 - t1, score_cpu_s=c2 - c1)
            arrays = list(out["scores"]) + list(out["proba"] or [])
            out["finite"] = bool(all(np.isfinite(np.asarray(a, dtype=float)).all() for a in arrays))
            out.update(n_features=monitor.n_features_, retained=monitor.retained_features(),
                       n_fit_rows=monitor.n_fit_rows_, n_fit_failures=monitor.n_fit_failures_,
                       diagnostics=monitor.diagnostics())
        except Exception as exc:  # reported, counted and checked by the notebook
            out["status"] = f"error: {type(exc).__name__}: {exc}"
    out["warnings"] = [(w.category.__name__, str(w.message).split("\n")[0][:160]) for w in caught]
    return out


def inner_evaluate(algorithm, params, X, y, fit_idx, val_idx, missing="median", seed=SEED):
    """Inner-fold validation AUROC and AP of one candidate (scores are not kept).

    A candidate whose validation scores are not all finite receives the status
    ``"non-finite scores"`` and no AUROC or AP, so it cannot be selected.
    """
    res = fit_and_score(algorithm, params, X, y, fit_idx, (val_idx,), missing=missing, seed=seed)
    auc = ap = np.nan
    status = res["status"]
    if status == "ok" and not res["finite"]:
        status = "non-finite scores"
    if status == "ok":
        s = res["scores"][0]
        ones = np.ones((1, s.size))
        auc = float(weighted_auroc(y[val_idx], s, ones)[0])
        ap = float(weighted_average_precision(y[val_idx], s, ones)[0])
    return {"status": status, "auroc": auc, "ap": ap, "finite": res["finite"],
            "fit_elapsed_s": res["fit_elapsed_s"], "fit_cpu_s": res["fit_cpu_s"],
            "n_features": res["n_features"], "warnings": res["warnings"]}


def select_candidate(inner):
    """Select by mean inner AUROC, then mean inner AP, then candidate order.

    ``inner`` has one row per candidate and inner fold with columns
    ``candidate``, ``auroc`` and ``ap``. Only candidates evaluated on every inner fold
    are eligible.
    """
    n_folds = inner["inner_fold"].nunique()
    agg = (inner.groupby("candidate")
           .agg(mean_auroc=("auroc", "mean"), mean_ap=("ap", "mean"), n_valid=("auroc", "count"))
           .reset_index())
    agg = agg[agg["n_valid"] == n_folds]
    if agg.empty:
        raise RuntimeError("no candidate evaluated on every inner fold")
    agg = agg.sort_values(["mean_auroc", "mean_ap", "candidate"], ascending=[False, False, True],
                          kind="mergesort")
    return int(agg["candidate"].iloc[0]), agg


# ----------------------------------------------------------------------------------------
# Thresholds and operational metrics
# ----------------------------------------------------------------------------------------
def calibrate_threshold(success_scores, target_fpr=0.05):
    """Conservative threshold from held-out calibration successes.

    With m calibration successes, at most k = floor(target * m) of them may raise an
    alarm. The threshold is the (k+1)-th largest success score and an alarm requires a
    score **strictly greater** than it, so tied scores never push the calibration FPR
    above k / m.
    """
    s = np.sort(np.asarray(success_scores, dtype=float))[::-1]
    m = s.size
    if m == 0:
        raise ValueError("no calibration successes")
    k = int(math.floor(target_fpr * m + 1e-9))
    threshold = float(s[k])
    return {"threshold": threshold, "n_calibration_successes": int(m), "allowed_false_alarms": k,
            "calibration_fpr": float(np.mean(s > threshold)), "fpr_resolution": 1.0 / m}


def operational_metrics(y, score, threshold):
    """Confusion counts and rates for the alarm rule ``score > threshold``."""
    y = np.asarray(y).astype(int)
    alarm = np.asarray(score, dtype=float) > threshold
    tp = int(np.sum(alarm & (y == 1)))
    fp = int(np.sum(alarm & (y == 0)))
    tn = int(np.sum(~alarm & (y == 0)))
    fn = int(np.sum(~alarm & (y == 1)))
    recall = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "recall": recall, "achieved_fpr": fpr,
            "precision": precision, "balanced_accuracy": 0.5 * (recall + 1 - fpr),
            "alarm_rate": float(alarm.mean())}


def retrospective_recall_at_fpr(y, score, target_fpr=0.05):
    """Largest recall on the evaluation ROC curve with FPR <= target (not deployable)."""
    fpr, tpr, _ = roc_curve(np.asarray(y).astype(int), np.asarray(score, dtype=float))
    return float(tpr[fpr <= target_fpr + 1e-12].max())


# ----------------------------------------------------------------------------------------
# Weighted discrimination metrics (vectorized over bootstrap weight matrices)
# ----------------------------------------------------------------------------------------
def _blocks(sorted_scores):
    return np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]


def weighted_mann_whitney(y, score, W):
    """Weighted Mann-Whitney numerator and pair weight for each row of W (B x n)."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(score, dtype=float)
    W = np.atleast_2d(np.asarray(W, dtype=float))
    order = np.argsort(s, kind="mergesort")
    starts = _blocks(s[order])
    Wo = W[:, order]
    pos = np.add.reduceat(Wo * y[order], starts, axis=1)
    neg = np.add.reduceat(Wo * ~y[order], starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    u = np.sum(pos * (below + 0.5 * neg), axis=1)
    return u, pos.sum(axis=1) * neg.sum(axis=1)


def weighted_auroc(y, score, W):
    """AUROC for each row of W: P(s_failure > s_success) + 0.5 P(tie), weights = multiplicities."""
    u, pairs = weighted_mann_whitney(y, score, W)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(pairs > 0, u / np.where(pairs > 0, pairs, 1), np.nan)


def weighted_average_precision(y, score, W):
    """Step-wise average precision sum_k (R_k - R_{k-1}) P_k over distinct thresholds.

    This is scikit-learn's ``average_precision_score`` (no interpolation), not the
    trapezoidal area under the precision-recall curve.
    """
    y = np.asarray(y).astype(bool)
    s = np.asarray(score, dtype=float)
    W = np.atleast_2d(np.asarray(W, dtype=float))
    order = np.argsort(-s, kind="mergesort")
    starts = _blocks(s[order])
    Wo = W[:, order]
    pos = np.add.reduceat(Wo * y[order], starts, axis=1)
    neg = np.add.reduceat(Wo * ~y[order], starts, axis=1)
    tp = np.cumsum(pos, axis=1)
    fp = np.cumsum(neg, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / np.where(tp + fp > 0, tp + fp, 1), 0.0)
        total = tp[:, -1]
        return np.where(total > 0, np.sum(pos * precision, axis=1) / np.where(total > 0, total, 1),
                        np.nan)


def stratified_auroc(y, score, strata, W):
    """AUROC over failure-success pairs that share a stratum (e.g. identical action count)."""
    y = np.asarray(y).astype(bool)
    strata = np.asarray(strata)
    W = np.atleast_2d(np.asarray(W, dtype=float))
    num = np.zeros(W.shape[0])
    den = np.zeros(W.shape[0])
    for g in np.unique(strata):
        m = strata == g
        if y[m].all() or (~y[m]).all():
            continue
        u, pairs = weighted_mann_whitney(y[m], np.asarray(score)[m], W[:, m])
        num += u
        den += pairs
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


# ----------------------------------------------------------------------------------------
# Paired group bootstrap
# ----------------------------------------------------------------------------------------
def stable_seed(*parts):
    """Deterministic 32-bit seed from arbitrary parts (independent of PYTHONHASHSEED)."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:8], 16)


def group_bootstrap_weights(groups, n_boot, seed):
    """Episode weights (n_boot x n): multiplicities of each episode's group in a resample."""
    groups = np.asarray(groups).astype(str)
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(unique.size, np.full(unique.size, 1.0 / unique.size), size=n_boot)
    return counts[:, inverse].astype(float)


def fold_weights(folds, groups, n_boot, seed):
    """Bootstrap weights per outer fold; draws depend only on the fold's set of groups.

    Two analyses evaluated on the same episodes therefore receive identical draws.
    """
    folds = np.asarray(folds)
    groups = np.asarray(groups).astype(str)
    out = {}
    for f in np.unique(folds):
        m = folds == f
        seed_f = stable_seed(seed, "fold", f, *np.unique(groups[m]))
        out[f] = (m, group_bootstrap_weights(groups[m], n_boot, seed_f))
    return out


def fold_aware_bootstrap(y, folds, scores, weights, strata=None):
    """Fold-mean AUROC and AP (point and bootstrap) for one score vector.

    Each fold's metric is computed with that fold's resampling weights and the folds are
    averaged with equal weight, as in the point estimate.
    """
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=float)
    res = {"auroc": [], "ap": [], "auroc_boot": 0.0, "ap_boot": 0.0}
    if strata is not None:
        res.update(strat=[], strat_boot=0.0)
    for f, (m, W) in weights.items():
        ones = np.ones((1, int(m.sum())))
        res["auroc"].append(float(weighted_auroc(y[m], scores[m], ones)[0]))
        res["ap"].append(float(weighted_average_precision(y[m], scores[m], ones)[0]))
        res["auroc_boot"] = res["auroc_boot"] + weighted_auroc(y[m], scores[m], W)
        res["ap_boot"] = res["ap_boot"] + weighted_average_precision(y[m], scores[m], W)
        if strata is not None:
            st = np.asarray(strata)[m]
            res["strat"].append(float(stratified_auroc(y[m], scores[m], st, ones)[0]))
            res["strat_boot"] = res["strat_boot"] + stratified_auroc(y[m], scores[m], st, W)
    n = len(weights)
    for k in [k for k in res if k.endswith("_boot")]:
        res[k] = res[k] / n
    return res


def percentile_ci(values, level=0.95):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    a = (1 - level) / 2
    return float(np.quantile(v, a)), float(np.quantile(v, 1 - a))


def bootstrap_p_value(diff_boot):
    """Two-sided percentile-bootstrap p-value for H0: difference = 0.

    A Monte Carlo quantity conditional on fixed out-of-fold predictions: it ignores refitting,
    hyperparameter selection and training-sample variability. With B replicates its smallest
    attainable value is 2 / (B + 1), a resolution limit of the simulation, not a bound on an
    exact p-value.
    """
    d = np.asarray(diff_boot, dtype=float)
    d = d[np.isfinite(d)]
    b = d.size
    lower = (np.sum(d <= 0) + 1) / (b + 1)
    upper = (np.sum(d >= 0) + 1) / (b + 1)
    return float(min(1.0, 2 * min(lower, upper)))


def holm_adjust(p_values):
    """Holm step-down adjusted p-values.

    Controls the family-wise error rate only to the extent that the input p-values are valid;
    it does not address dependence created by overlapping training sets across outer folds.
    """
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = p.size
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def frame_digest(df):
    """SHA-256 of a DataFrame's values and column names (for determinism checks)."""
    h = hashlib.sha256()
    h.update("|".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()
