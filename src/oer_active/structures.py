"""Work on 3D structures: make RAC features, and check that an optimised geometry kept its shape.

Needs the optional packages: pip install "oer-active[structures]"
"""

import numpy as np

PROPERTIES = ["electronegativity", "size", "polarizability", "nuclear_charge"]
OCTAHEDRAL = 6


def nearest(positions, centre, count):
    """(indices of the `count` atoms closest to atom `centre`, every distance from it)"""
    if len(positions) <= count:
        raise ValueError(f"need more than {count} atoms, got {len(positions)}")
    distances = np.linalg.norm(positions - positions[centre], axis=1)
    order = np.argsort(distances, kind="stable")
    return order[order != centre][:count], distances


def make_racs(xyz_file, metal_depth=4, ligand_depth=1, octahedral=True):
    """Feature name -> value, for one complex with a single metal atom."""
    from molSimplify.Classes.mol3D import mol3D
    from molSimplify.Informatics.autocorrelation import atom_only_autocorrelation, atom_only_deltametric

    molecule = mol3D()
    molecule.readfromxyz(str(xyz_file))
    metal = molecule.findMetal()[0]
    ligands, _ = nearest(np.array(molecule.coordsvect()), metal, OCTAHEDRAL if octahedral else OCTAHEDRAL - 1)
    racs = {}
    for scope, atoms, depth in (("MC", metal, metal_depth), ("LC", [int(i) for i in ligands], ligand_depth)):
        for kind, function in (("mult", atom_only_autocorrelation), ("diff", atom_only_deltametric)):
            for name in PROPERTIES:
                values = np.ravel(function(molecule, name, depth, atoms, oct=octahedral))
                # A difference at depth 0 compares an atom with itself, so it is always zero.
                racs |= {f"{scope}-{kind}-{name}-{k}": float(v) for k, v in enumerate(values) if kind == "mult" or k}
    return racs


def coordination_problem(initial, final, max_stretch=1.2, neighbours=OCTAHEDRAL):
    """What went wrong around the metal between two ASE structures of the same complex, or None if nothing did.

    The paper's flagged structures were then checked by eye.
    """
    metal = int(np.argmax(initial.get_atomic_numbers()))
    before, start = nearest(initial.get_positions(), metal, neighbours)
    after, end = nearest(final.get_positions(), metal, neighbours)
    if set(before) != set(after):
        return f"atoms bound to the metal changed from {sorted(map(int, before))} to {sorted(map(int, after))}"
    stretched = [int(i) for i in before if end[i] > max_stretch * start[i]]
    return (
        f"bonds from the metal to atoms {sorted(stretched)} grew by over {max_stretch - 1:.0%}" if stretched else None
    )
