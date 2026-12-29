"""Bayesian optimisation: how quickly does the model find the best catalyst among metals it has never seen?"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from oer_active.models import fit, gaussian_process

TARGET_EV = 1.7  # the ideal G(O*) - G(HO*)


def expected_improvement(mean, std, best_distance, target=TARGET_EV):
    """How much closer to the target than `best_distance` a catalyst is expected to be."""
    gain = best_distance - np.abs(target - mean)
    return gain * norm.cdf(gain / std) + std * norm.pdf(gain / std)


def probability_of_improvement(mean, std, best_distance, target=TARGET_EV):
    return norm.cdf((best_distance - np.abs(target - mean)) / std)


ACQUISITIONS = {"ei": expected_improvement, "pi": probability_of_improvement}


@dataclass
class SearchResult:
    order: list[int]  # row numbers in the dataset, in the order they were tried
    distance_to_best: np.ndarray  # eV between the best catalyst tried so far and the best there is
    cumulative_regret: np.ndarray  # eV

    @property
    def evaluations_to_best(self):
        return int(np.argmax(self.distance_to_best == 0)) + 1


def search(dataset, held_out_metals, acquisition="ei", target=TARGET_EV, model=None):
    """Train on the other metals, then try the held-out catalysts one at a time, refitting after each."""
    held_out = np.isin(dataset.metals, held_out_metals)
    if not held_out.any() or held_out.all():
        raise ValueError(f"cannot hold out {held_out_metals}: the data has {sorted(set(dataset.metals))}")
    model = gaussian_process() if model is None else model
    score = ACQUISITIONS[acquisition]
    distance = np.abs(dataset.energies - target)
    known, pool = list(np.flatnonzero(~held_out)), list(np.flatnonzero(held_out))
    # As in the paper, the search starts from a catalyst at 0 eV and ignores how good the training metals are.
    best_distance = abs(target)
    order, regret = [], []
    while pool:
        fit(model, dataset.features[known], dataset.energies[known])
        mean, std = model.predict(dataset.features[pool], return_std=True)
        ideal = pool[np.argmin(distance[pool])]
        chosen = pool.pop(int(np.argmax(score(mean, std, best_distance, target))))
        regret.append(abs(dataset.energies[ideal] - dataset.energies[chosen]))
        best_distance = min(best_distance, distance[chosen])
        known.append(chosen)
        order.append(int(chosen))
    found = np.minimum.accumulate(distance[order]) - distance[order].min()
    return SearchResult(order, found, np.cumsum(regret))
