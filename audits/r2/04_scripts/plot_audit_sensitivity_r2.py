"""Summarize the change in audited mass, empirical coverage and prior likelihood."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from verify_tables import ROOT

RULES = ("center", "center_four_channels", "overlap")
LABELS = ("Bin center\n5 channels", "Bin center\n4 channels", "Bin overlap\n5 channels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "verification")
    parser.add_argument("--out", type=Path, default=ROOT / "verification/figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    specs = pd.read_csv(args.inputs / "mps_box_replay_by_seed.csv")
    empirical = pd.read_csv(args.inputs / "observed_box_acceptance.csv")
    empirical = empirical.query("split == 'holdout'").set_index("rule")
    references = pd.read_csv(args.inputs / "learned_prior_nll.csv").query("feature == 'joint'").set_index("variant")
    weights = pd.read_csv(args.inputs / "mps_prior_nll.csv")
    style = {"full": ("Residual Full", "#315979"), "no_bound_exact": ("Without exact penalty", "#b35327")}

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for i, rule in enumerate(RULES):
        row = empirical.loc[rule]
        for j, (model, (name, color)) in enumerate(style.items()):
            values = specs[(specs.variant == model) & (specs.rule == rule)].mass.to_numpy()
            x = i + [-.12, .12][j]
            ax.scatter(x, values.mean(), color=color, label=name if i == 0 else None, zorder=3)
            ax.scatter(x + np.linspace(-.025, .025, len(values)), values, s=12, color=color, alpha=.45)
        ax.text(i, .8, f"{row.passing_windows}/{row.windows}", ha="center", fontsize=8, color="#2f3b46")
    ax.set(yscale="log", xticks=range(len(RULES)), xticklabels=LABELS, ylabel="Exact joint allowed mass",
           ylim=(8e-9, 1.5), title="A   Mask sensitivity and observed coverage")
    ax.legend(frameon=False, loc="lower right", fontsize=8)

    models = [
        ("Uniform", references.loc["uniform", "nll_nats_per_site"]),
        ("Learned independent", references.loc["learned_independent", "nll_nats_per_site"]),
        ("Residual Full", weights.query("variant=='full'").nll_nats_per_site.mean()),
        ("Per-channel Markov", references.loc["feature_markov", "nll_nats_per_site"]),
    ]
    for i, (label, score) in enumerate(models):
        color = "#315979" if label == "Residual Full" else "#547d69"
        bx.barh(i, score, color=color, height=.56)
        bx.text(score + .035, i, f"{score:.3f}", va="center", fontsize=9)
    bx.set(yticks=range(len(models)), yticklabels=[x[0] for x in models],
           xlim=(0, 2.38), xlabel="Held-out negative log-likelihood (nats/site)",
           title="B   Prior density benchmark")
    bx.invert_yaxis()
    for axis in [ax, bx]:
        axis.spines[["top", "right"]].set_visible(False)
    for suffix in ["pdf", "png"]:
        fig.savefig(args.out / f"09_mask_sensitivity_and_baselines.{suffix}", dpi=185, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
