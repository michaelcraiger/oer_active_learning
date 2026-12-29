"""Reproduce the calculations of Craig & García-Melchor, Molecules 2021, 26, 6362."""

import argparse
from pathlib import Path

from joblib import Parallel, delayed

from oer_active.data import TARGETS, load
from oer_active.models import gaussian_process, leave_one_out, tune
from oer_active.search import ACQUISITIONS, search

HOLDOUTS = ["Cr,Mn,Fe", "Cr,Fe", "Mn,Fe", "Cr,Mn", "Fe", "Mn", "Cr"]


def validate(args):
    depths = [(m, k) for m in (2, 3, 4) for k in (0, 1)] if args.all_depths else [(args.metal_depth, args.ligand_depth)]
    for metal_depth, ligand_depth in depths:
        dataset = load(args.target, metal_depth, ligand_depth)
        result = leave_one_out(gaussian_process(args.seed), dataset.features, dataset.energies, with_std=True)
        print(
            f"metal depth {metal_depth}, ligand depth {ligand_depth}: {len(dataset.names)} catalysts, "
            f"MAE {result.mae:.3f} eV, RMSE {result.rmse:.3f} eV"
        )
    if args.plot:
        from oer_active.plots import parity

        parity(dataset, result, args.target, args.plot)


def run_searches(args):
    dataset = load()
    model = gaussian_process(args.seed, args.restarts)
    jobs = (delayed(search)(dataset, metals.split(","), args.acquisition, model=model) for metals in args.hold_out)
    results = dict(zip(args.hold_out, Parallel(-1)(jobs), strict=True))
    for metals, result in results.items():
        print(f"{metals:10s} best of {len(result.order)} catalysts found after {result.evaluations_to_best}")
    if args.plot:
        from oer_active.plots import plot_searches

        plot_searches(results, args.plot)


def run_tuning(args):
    study = tune(load(), args.trials, args.seed)
    print(f"best RMSE {study.best_value:.4f} eV with {study.best_params}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="oer-active", description=__doc__)
    commands = parser.add_subparsers(required=True)

    sub = commands.add_parser("validate", help="leave-one-out error of the Gaussian process")
    sub.add_argument("--target", choices=TARGETS, default="oh-to-o")
    sub.add_argument("--metal-depth", type=int, default=3, choices=range(5))
    sub.add_argument("--ligand-depth", type=int, default=0, choices=range(2))
    sub.add_argument("--all-depths", action="store_true", help="the paper's grid of feature depths")
    sub.add_argument("--plot", type=Path, metavar="FILE")
    sub.add_argument("--seed", type=int, default=0)
    sub.set_defaults(run=validate)

    sub = commands.add_parser("search", help="active learning on metals left out of the training data")
    sub.add_argument("--hold-out", nargs="+", default=HOLDOUTS, metavar="METALS", help="e.g. Fe or Cr,Mn")
    sub.add_argument("--acquisition", choices=ACQUISITIONS, default="ei")
    sub.add_argument("--restarts", type=int, default=20, help="optimiser restarts per fit; fewer is faster")
    sub.add_argument("--plot", type=Path, metavar="FILE")
    sub.add_argument("--seed", type=int, default=0)
    sub.set_defaults(run=run_searches)

    sub = commands.add_parser("tune", help="random search over other regression models")
    sub.add_argument("--trials", type=int, default=100)
    sub.add_argument("--seed", type=int, default=42)
    sub.set_defaults(run=run_tuning)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
