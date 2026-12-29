"""The 251 catalysts of the paper: DFT energies and revised autocorrelation (RAC) features."""

import csv
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

TARGETS = {
    "oh-to-o": "oh_to_o_eV",  # G(O*, M(IV)) - G(HO*, M(III)): all 251 catalysts
    "o4-to-o5": "o4_to_o5_eV",  # G(O*, M(V)) - G(O*, M(IV)): 54 catalysts
}


@dataclass
class Dataset:
    names: list[str]
    features: np.ndarray
    energies: np.ndarray  # eV
    feature_names: list[str]

    @property
    def metals(self):
        return np.array([name[:2] for name in self.names])


def read_table(name):
    with (files("oer_active") / "data" / name).open(newline="") as file:
        return list(csv.DictReader(file))


def load(target="oh-to-o", metal_depth=3, ligand_depth=0):
    """Features reach `metal_depth` bonds from the metal and `ligand_depth` bonds from the atoms bound to it."""
    if metal_depth not in range(5) or ligand_depth not in range(2):
        raise ValueError("the stored features have metal_depth 0-4 and ligand_depth 0-1")
    energies = {row["catalyst"]: row[TARGETS[target]] for row in read_table("binding_energies.csv")}
    rows = [row for row in read_table("racs.csv") if energies[row["catalyst"]]]
    deepest = {"MC": metal_depth, "LC": ligand_depth}
    columns = [c for c in rows[0] if c != "catalyst" and int(c.rsplit("-", 1)[1]) <= deepest[c[:2]]]
    return Dataset(
        [row["catalyst"] for row in rows],
        np.array([[float(row[c]) for c in columns] for row in rows]),
        np.array([float(energies[row["catalyst"]]) for row in rows]),
        columns,
    )
