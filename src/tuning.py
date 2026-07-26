"""Time-series cross-validation and hyperparameter search for the ML learner.

Ordinary k-fold cross-validation is invalid on a time series: shuffling rows lets the
model train on the future and test on the past, which inflates the score and would
never survive contact with production. The splitter here is strictly forward looking,
so every validation fold sits entirely after the data used to fit it.

The search is deliberately small. A grid of a few dozen fits, scored on a genuinely
out-of-sample criterion, is more defensible than a large random search scored on
something leaky, and it keeps the whole pipeline reproducible in a few minutes.
"""
from __future__ import annotations

import itertools
import logging
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from .features import feature_columns, make_supervised

logger = logging.getLogger(__name__)


def time_series_splits(
    n: int, n_splits: int = 5, test_size: int = 12
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits of an ordered index.

    Yields ``(train_idx, test_idx)`` pairs where every training index is strictly
    smaller than every test index in the same fold, mirroring the rolling-origin
    backtest used for the headline evaluation.
    """
    if n_splits < 1:
        raise ValueError("n_splits must be at least 1.")
    min_train = n - n_splits * test_size
    if min_train < test_size:
        raise ValueError(
            f"Not enough observations ({n}) for {n_splits} splits of size {test_size}."
        )
    for i in range(n_splits):
        train_end = min_train + i * test_size
        yield np.arange(0, train_end), np.arange(train_end, train_end + test_size)


def _score_params(
    x: pd.DataFrame, y: pd.Series, params: dict, n_splits: int, test_size: int, seed: int
) -> float:
    """Mean absolute error of one parameter set across the forward-chaining folds."""
    errs = []
    for train_idx, test_idx in time_series_splits(len(x), n_splits, test_size):
        model = GradientBoostingRegressor(random_state=seed, **params)
        model.fit(x.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(x.iloc[test_idx])
        errs.append(np.mean(np.abs(y.iloc[test_idx].to_numpy() - pred)))
    return float(np.mean(errs))


def tune_gradient_boosting(series: pd.Series, cfg: dict) -> dict[str, Any]:
    """Grid search the gradient-boosting hyperparameters under time-series CV.

    Scored on one-step-ahead error in differenced space, which is the quantity the
    learner is actually trained to predict. The multi-step index-level performance is
    then measured separately by the rolling-origin backtest, so tuning and headline
    evaluation never share a criterion.
    """
    tcfg = cfg["tuning"]
    seed = cfg["models"]["gradient_boosting"]["random_state"]

    design = make_supervised(series.astype(float), cfg).dropna()
    cols = feature_columns(design)
    x, y = design[cols], design["y"]

    grid = tcfg["param_grid"]
    keys = list(grid)
    combos = [
        dict(zip(keys, vals, strict=True))
        for vals in itertools.product(*(grid[k] for k in keys))
    ]
    logger.info("tuning: %d parameter combinations over %d folds", len(combos), tcfg["n_splits"])

    scored = []
    for params in combos:
        score = _score_params(
            x, y, params, tcfg["n_splits"], tcfg["test_size_months"], seed
        )
        scored.append({"params": params, "cv_mae": score})

    scored.sort(key=lambda r: r["cv_mae"])
    best = scored[0]
    default = dict(cfg["models"]["gradient_boosting"])
    default.pop("random_state", None)
    default_score = _score_params(
        x, y, default, tcfg["n_splits"], tcfg["test_size_months"], seed
    )

    logger.info(
        "tuning: best cv_mae=%.6f with %s (config default scores %.6f)",
        best["cv_mae"], best["params"], default_score,
    )
    return {
        "n_candidates": len(scored),
        "n_splits": tcfg["n_splits"],
        "test_size_months": tcfg["test_size_months"],
        "best_params": best["params"],
        "best_cv_mae": best["cv_mae"],
        "config_default_params": default,
        "config_default_cv_mae": default_score,
        "improvement_vs_default_pct": (
            (default_score - best["cv_mae"]) / default_score * 100.0
        ),
        "ranking": scored[:10],
    }


def feature_importance(series: pd.Series, cfg: dict, params: dict | None = None) -> pd.DataFrame:
    """Impurity-based and permutation feature importance for the fitted learner.

    Both are reported because they answer different questions and often disagree.
    Impurity importance is cheap but biased towards high-cardinality continuous
    features; permutation importance measures the actual loss in predictive accuracy
    when a feature is shuffled, which is closer to what a reader means by importance.
    """
    from sklearn.inspection import permutation_importance

    p = dict(cfg["models"]["gradient_boosting"])
    seed = p.pop("random_state", 42)
    if params:
        p.update(params)

    design = make_supervised(series.astype(float), cfg).dropna()
    cols = feature_columns(design)
    x, y = design[cols], design["y"]

    # Hold out the final year so permutation importance is measured out of sample.
    split = len(x) - 12
    model = GradientBoostingRegressor(random_state=seed, **p)
    model.fit(x.iloc[:split], y.iloc[:split])

    perm = permutation_importance(
        model, x.iloc[split:], y.iloc[split:], n_repeats=20, random_state=seed
    )
    out = pd.DataFrame({
        "feature": cols,
        "impurity_importance": model.feature_importances_,
        "permutation_importance": perm.importances_mean,
        "permutation_std": perm.importances_std,
    })
    return out.sort_values("permutation_importance", ascending=False).reset_index(drop=True)
