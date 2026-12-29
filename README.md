# Active learning for molecular oxygen evolution (OER) catalysts

Screening catalysts with density functional theory (DFT) is slow. This Python package uses **active learning (Bayesian optimisation with Gaussian processes)** to choose which molecular water oxidation catalyst to calculate next, so that the best one is found in far fewer calculations. It contains the data and code for:

> M. J. Craig and M. García-Melchor, [Applying Active Learning to the Screening of Molecular Oxygen Evolution Catalysts](https://doi.org/10.3390/molecules26216362), *Molecules* **2021**, *26*, 6362 (open access).

<p align="center"><img src="docs/overview.jpg" width="520" alt="Active learning workflow for molecular oxygen evolution catalysts: DFT energies of M-OH and M-O intermediates train a model that picks the next catalyst"></p>

## Results

The model learns from some metals, then searches catalysts of metals it has never seen. It is looking for the binding energy difference closest to the ideal 1.7 eV.

| Metals held out | Catalysts to search | Tries needed to reach the best one |
|---|---|---|
| Fe | 45 | 5 |
| Cr | 52 | 6 |
| Mn | 36 | 13 |
| Cr, Mn | 88 | 11 |
| Mn, Fe | 81 | 16 |
| Cr, Fe | 97 | 26 |
| Cr, Mn, Fe | 133 | 12 |

![Active learning convergence: distance to the best oxygen evolution catalyst, and cumulative regret, against the number of catalysts tried](docs/search.png)

Trained on all but one catalyst, the Gaussian process predicts the one left out to within 0.06 eV on average:

<p align="center"><img src="docs/parity.png" width="460" alt="Gaussian process predictions against DFT energies for 251 Fe, Co, Mn, Cr and Ru catalysts"></p>

## Install

You need Python 3.10 or newer.

```bash
git clone https://github.com/michaelcraiger/oer_active_learning && cd oer_active_learning
pip install -e .
```

## Reproduce the paper

```bash
oer-active validate --all-depths             # Gaussian process error for each depth of the features
oer-active validate --target o4-to-o5        # the second descriptor, M(IV)-O to M(V)-O
oer-active search --plot search.png          # active learning, expected improvement (a minute or two)
oer-active search --acquisition pi           # the same with probability of improvement
oer-active tune                              # random search over SVR, random forests and kernel ridge (slow)
```

Or from Python:

```python
from oer_active import gaussian_process, leave_one_out, load, search

catalysts = load()  # 251 catalysts: names, features, DFT energies
result = search(catalysts, ["Fe"])  # hold out iron, then look for the best iron catalyst
print([catalysts.names[i] for i in result.order[:5]], result.evaluations_to_best)
```

## Data

| Path | Contents |
|---|---|
| `src/oer_active/data/binding_energies.csv` | ΔG(O\*, M(IV)) − ΔG(HO\*, M(III)) for 251 catalysts, and ΔG(O\*, M(V)) − ΔG(O\*, M(IV)) for 60, in eV, from Gaussian calculations |
| `src/oer_active/data/racs.csv` | [Revised autocorrelation (RAC)](https://doi.org/10.1039/C7SC01247K) features of the 251 catalysts |
| `structures/` | Starting geometries of the HO\* intermediates |

`oer_active.structures` makes RAC features for new complexes, and checks that the atoms around the metal stayed in place during an optimisation. It needs `pip install -e ".[structures]"`.

## Versions

Version 2 is a tidy-up of the notebooks published with the paper, which are kept at the tag [`paper-2021`](https://github.com/michaelcraiger/oer_active_learning/tree/paper-2021). The method and data are the same. Given the same random numbers, both versions try the catalysts in the same order, and the tests check the new code against the errors saved in the original notebooks. The table above uses new random seeds, so it can differ slightly from the figures in the paper.

## Cite

```bibtex
@article{craig2021active,
  title   = {Applying Active Learning to the Screening of Molecular Oxygen Evolution Catalysts},
  author  = {Craig, Michael John and Garc{\'i}a-Melchor, Max},
  journal = {Molecules},
  volume  = {26},
  number  = {21},
  pages   = {6362},
  year    = {2021},
  doi     = {10.3390/molecules26216362}
}
```

Related: [FEFOS](https://github.com/michaelcraiger/fefos) predicts the formation energies of mixed oxides from oxidation states.
