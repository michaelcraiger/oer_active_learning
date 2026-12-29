import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOURS = {"Fe": "#F16745", "Co": "#4CC3D9", "Mn": "#E0A100", "Cr": "#404040", "Ru": "#93648D"}
LABELS = {
    "oh-to-o": r"$\Delta G_{O(IV)*} - \Delta G_{HO(III)*}$ (eV)",
    "o4-to-o5": r"$\Delta G_{O(V)*} - \Delta G_{O(IV)*}$ (eV)",
}


def parity(dataset, validation, target, path):
    fig, ax = plt.subplots(figsize=(5.6, 5), layout="constrained")
    for metal, colour in COLOURS.items():
        rows = dataset.metals == metal
        if rows.any():
            ax.errorbar(
                validation.predicted[rows], validation.actual[rows], xerr=validation.std[rows], fmt="o", color=colour,
                alpha=0.55, markersize=6, label=metal,
            )  # fmt: skip
    limits = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(limits, limits, "k--", lw=1)
    ax.set(xlim=limits, ylim=limits, xlabel=f"Predicted {LABELS[target]}", ylabel=f"DFT {LABELS[target]}")
    ax.set_title(f"Leave-one-out: MAE {validation.mae:.2f} eV, RMSE {validation.rmse:.2f} eV", fontsize=11)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_searches(results, path):
    """`results` maps a label to a SearchResult."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for label, result in results.items():
        tried = range(1, len(result.order) + 1)
        axes[0].plot(tried, result.distance_to_best, label=f"{label} ({len(result.order)})")
        axes[1].plot(tried, result.cumulative_regret)
    axes[0].set(xlabel="Catalysts tried", ylabel="Distance to the best catalyst (eV)", xscale="log")
    axes[1].set(xlabel="Catalysts tried", ylabel="Cumulative regret (eV)", xscale="log")
    axes[0].legend(title="Held-out metals (catalysts)", frameon=False, fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)
