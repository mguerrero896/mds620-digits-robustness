"""Return offsets within an unlabelled pool in its existing order.

Only probabilities (or a count) cross this boundary. No model, data, annotations,
evaluation set, or oracle is available to the acquisition rule.
"""

import numpy as np


def query_margin_sampling(probabilities, batch_size):
    top = np.sort(probabilities, axis=1)[:, -2:]
    return np.argsort(top[:, 1] - top[:, 0], kind="stable")[:batch_size]


def query_entropy_sampling(probabilities, batch_size):
    entropy = -(probabilities * np.log(probabilities + 1e-12)).sum(axis=1)
    return np.argsort(-entropy, kind="stable")[:batch_size]


def query_random(pool_size, batch_size, seed):
    return np.random.RandomState(seed).choice(pool_size, size=batch_size, replace=False)
