"""Values marked "paper" are the saved outputs of the notebooks published in 2021 (git tag paper-2021)."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from oer_active import gaussian_process, leave_one_out, load, search
from oer_active.cli import main
from oer_active.search import expected_improvement, probability_of_improvement
from oer_active.structures import coordination_problem, make_racs

STRUCTURES = Path(__file__).parents[1] / "structures"


def test_data():
    dataset = load()
    assert len(dataset.names) == 251 and dataset.features.shape == (251, 32)
    assert dataset.energies[dataset.names.index("Ru_3a1_18")] == 1.0163591235874565
    assert set(dataset.metals) == {"Co", "Cr", "Fe", "Mn", "Ru"}
    assert [load("oh-to-o", m, k).features.shape[1] for m in (2, 3, 4) for k in (0, 1)] == [24, 32, 32, 40, 40, 48]
    assert len(load("o4-to-o5").names) == 54
    with pytest.raises(ValueError):
        load(metal_depth=5)


@pytest.mark.parametrize(
    "model, paper_rmse",
    [
        (SVR(epsilon=0.49620663324183856, C=0.2665116749055355), 0.28547498405378946),
        (KernelRidge(kernel="rbf", alpha=160.81644333698446), 1.1177404498494945),
        (KernelRidge(kernel="linear", alpha=389.20778671737577), 1.5317147287908155),
    ],
)
def test_other_regressors_match_the_paper(model, paper_rmse):
    dataset = load()
    result = leave_one_out(make_pipeline(StandardScaler(), model), dataset.features, dataset.energies)
    assert result.rmse == pytest.approx(paper_rmse, abs=1e-6)


@pytest.mark.parametrize("target, paper_rmse", [("oh-to-o", 0.08), ("o4-to-o5", 0.21)])
def test_gaussian_process_matches_the_paper(target, paper_rmse):
    dataset = load(target)
    result = leave_one_out(gaussian_process(restarts=2), dataset.features, dataset.energies, with_std=True)
    assert result.rmse == pytest.approx(paper_rmse, abs=0.005)
    assert (result.std > 0).all()


def test_acquisition_functions():
    # A certain prediction gains exactly the distance it closes, or nothing.
    assert expected_improvement(1.6, 1e-9, 0.3) == pytest.approx(0.2)
    assert expected_improvement(1.0, 1e-9, 0.3) == pytest.approx(0)
    assert probability_of_improvement(1.4, 0.1, 0.3) == pytest.approx(0.5)


def test_search_tries_everything_once_and_beats_chance():
    dataset = load()
    result = search(dataset, ["Fe"], model=gaussian_process(restarts=1))
    iron = np.flatnonzero(dataset.metals == "Fe")
    assert sorted(result.order) == list(iron)
    assert result.distance_to_best[-1] == 0 and (np.diff(result.distance_to_best) <= 0).all()
    assert (np.diff(result.cumulative_regret) >= -1e-12).all()
    assert result.evaluations_to_best < len(iron) / 4  # picking at random needs half of them on average


def test_search_needs_metals_on_both_sides():
    for metals in (["Au"], ["Co", "Cr", "Fe", "Mn", "Ru"]):
        with pytest.raises(ValueError, match="cannot hold out"):
            search(load(), metals)


def test_coordination_problem():
    from ase import Atoms

    octahedron = np.array([[0, 0, 0], [2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 2], [0, 0, -2], [4, 0, 0.0]])
    start = Atoms("FeN6O", octahedron)
    assert coordination_problem(start, start) is None
    stretched, swapped = octahedron.copy(), octahedron.copy()
    stretched[1, 0] = 2.6
    swapped[[1, 7]] = swapped[[7, 1]]
    assert "grew by over 20%" in coordination_problem(start, Atoms("FeN6O", stretched))
    assert "changed from" in coordination_problem(start, Atoms("FeN6O", swapped))


def test_racs_regenerate_from_the_structures():
    pytest.importorskip("molSimplify")
    dataset = load(metal_depth=4, ligand_depth=1)
    for row in range(0, 251, 50):
        racs = make_racs(STRUCTURES / f"{dataset.names[row].rstrip('_')}_OH.xyz")
        assert [racs[name] for name in dataset.feature_names] == pytest.approx(dataset.features[row])


def test_command_line(tmp_path, capsys):
    main(["search", "--hold-out", "Fe", "--restarts", "0", "--plot", str(tmp_path / "search.png")])
    main(["validate", "--target", "o4-to-o5", "--plot", str(tmp_path / "parity.png")])
    assert "best of 45 catalysts" in capsys.readouterr().out
    assert (tmp_path / "search.png").exists() and (tmp_path / "parity.png").exists()
