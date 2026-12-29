import numpy as np

from uplift_budget import models


def test_s_learner_ranks_rows_by_their_true_uplift() -> None:
    rng = np.random.default_rng(0)
    n = 100_000
    x = rng.normal(size=(n, 3)).astype(np.float32)
    t = (rng.random(n) < 0.5).astype(np.int64)
    uplift = 0.1 * (x[:, 0] > 0)
    y = (rng.random(n) < 0.1 + t * uplift).astype(np.int64)

    model = models.fit_s_learner(x, t, y, seed=0)
    score = models.s_learner_uplift(model, x)

    assert score[x[:, 0] > 0].mean() - score[x[:, 0] <= 0].mean() > 0.05


def test_with_treatment_appends_one_column_per_row() -> None:
    x = np.zeros((3, 2), dtype=np.float32)
    assert models.with_treatment(x, 1)[:, -1].tolist() == [1, 1, 1]
    assert models.with_treatment(x, np.array([0, 1, 0])).shape == (3, 3)
