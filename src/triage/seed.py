"""Random seed handling."""

import random

import numpy as np


def set_seed(seed: int) -> np.random.Generator:
    """Seed Python and NumPy global state and return a dedicated generator.

    scikit-learn estimators should also get ``random_state=seed`` explicitly, and
    deep learning libraries need their own seeding.
    """
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)
