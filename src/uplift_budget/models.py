import lightgbm as lgb
import numpy as np

from uplift_budget.config import (
    EARLY_STOPPING_FRACTION,
    EARLY_STOPPING_ROUNDS,
    MAX_ROUNDS,
    MODEL_PARAMS,
    PROPENSITY_CLIP,
)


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
