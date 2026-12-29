from typing import Any

import lightgbm as lgb
import numpy as np

from uplift_budget import evaluate
from uplift_budget.config import (
    EARLY_STOPPING_FRACTION,
    EARLY_STOPPING_ROUNDS,
    MAX_ROUNDS,
    MODEL_PARAMS,
    OUTCOMES,
    PROPENSITY_CLIP,
)

Rows = dict[str, np.ndarray]


def fit_classifier(features: np.ndarray, labels: np.ndarray, seed: int) -> lgb.Booster:
    """LightGBM classifier, early-stopped on a seeded slice of the rows it is given."""
    held_out = np.random.default_rng(seed).random(len(labels)) < EARLY_STOPPING_FRACTION
    fit = lgb.Dataset(features[~held_out], label=labels[~held_out])
    stop = lgb.Dataset(features[held_out], label=labels[held_out], reference=fit)
    return lgb.train(
        {**MODEL_PARAMS, "seed": seed},
        fit,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[stop],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )


def fit_arm_models(
    features: np.ndarray, treatment: np.ndarray, outcome: np.ndarray, seed: int
) -> tuple[lgb.Booster, lgb.Booster]:
    """Outcome models for the treated arm and the control arm, each fitted on its own rows."""
    treated = treatment == 1
    return (
        fit_classifier(features[treated], outcome[treated], seed),
        fit_classifier(features[~treated], outcome[~treated], seed),
    )


def predict(model: lgb.Booster, features: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(features, num_iteration=model.best_iteration))


def propensity(model: lgb.Booster, features: np.ndarray) -> np.ndarray:
    return np.asarray(np.clip(predict(model, features), *PROPENSITY_CLIP), dtype=np.float64)


def with_treatment(features: np.ndarray, treatment: np.ndarray | int) -> np.ndarray:
    """Features with treatment appended as the last column, as the S-learner sees them."""
    column = np.asarray(treatment, dtype=features.dtype).reshape(-1, 1)
    column = np.broadcast_to(column, (len(features), 1))
    return np.hstack([features, column])


def fit_s_learner(
    features: np.ndarray, treatment: np.ndarray, outcome: np.ndarray, seed: int
) -> lgb.Booster:
    """One outcome model for both arms, with treatment as a feature."""
    return fit_classifier(with_treatment(features, treatment), outcome, seed)


def s_learner_uplift(model: lgb.Booster, features: np.ndarray) -> np.ndarray:
    treated, control = with_treatment(features, 1), with_treatment(features, 0)
    return np.asarray(predict(model, treated) - predict(model, control), dtype=np.float64)


def fit_and_score(train: Rows, valid: Rows, seed: int) -> dict[str, Any]:
    """Fit every model on train with one seed; return the validation scores they give."""
    x, t = valid["features"], valid["treatment"]
    propensity_model = fit_classifier(train["features"], train["treatment"], seed)
    e = propensity(propensity_model, x)
    fit: dict[str, Any] = {
        "e": e,
        "psi": {},
        "mu": {},
        "best_iterations": {"propensity": propensity_model.best_iteration},
    }
    for outcome in OUTCOMES:
        treated_model, control_model = fit_arm_models(
            train["features"], train["treatment"], train[outcome], seed
        )
        mu1, mu0 = predict(treated_model, x), predict(control_model, x)
        fit["mu"][outcome] = (mu1, mu0)
        fit["psi"][outcome] = evaluate.aipw_scores(valid[outcome], t, e, mu1, mu0)
        fit["best_iterations"][f"{outcome}_treated"] = treated_model.best_iteration
        fit["best_iterations"][f"{outcome}_control"] = control_model.best_iteration
    # The conversion baseline is the treated-arm conversion model itself.
    fit["scores"] = {
        # A stream separate from the one policy_orders uses to break ties.
        "random": np.random.default_rng([seed, 1]).random(len(t)),
        "conversion_model": fit["mu"]["conversion"][0],
    }
    return fit
