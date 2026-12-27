"""Private figures for derived WSELOB-2017 forecasts.

Adam Marszałek (2023), DOI 10.17632/3g4mhdp899.1, CC BY 4.0.
Changes are plots of held-date reliability and common-key selective risk.
"""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

MODELS = {
    "constant": ("Training prevalence", "#5f646b", "s"),
    "imbalance_l1": ("L1 imbalance + side", "#be591d", "^"),
    "aggregate_with_count": ("Aggregate + count", "#146b63", "o"),
    "order_aware": ("Order-aware", "#493989", "D"),
}
CREDIT = "Adam Marszałek (2023), WSELOB-2017 V1, CC BY 4.0. DOI 10.17632/3g4mhdp899.1"


def footer(fig, note):
    fig.text(.09, .065, note, fontsize=8.4, color="#303b48")
    fig.text(.09, .031, CREDIT, fontsize=8.4, color="#303b48")


def save(fig, output, name):
    fig.savefig(output / name, dpi=170, metadata={
        "Title": name, "Author": "QueueLab",
        "Description": CREDIT + ". Private, exploratory score plot on the three development holdout dates.",
    })
    plt.close(fig)


def make_figures(output, reliability, risk):
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    fig.subplots_adjust(left=.13, right=.96, top=.89, bottom=.22)
    ax.plot([0, 1], [0, 1], color="#929ba5", linewidth=1, linestyle="--", label="Perfect reliability")
    for model, (label, color, marker) in MODELS.items():
        rows = [row for row in reliability if row["session"] == "equal_date" and row["model"] == model]
        ax.plot([r["mean_probability"] for r in rows], [r["frequency"] for r in rows],
                marker=marker, color=color, label=label, linewidth=1.35, markersize=4)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean forecast in probability band",
           ylabel="Observed loss frequency", title="Reliability of 30-second displayed-depth forecasts")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(color="#e2e6eb", linewidth=.7)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    footer(fig, "Three held development sessions · equal-date weights · fixed deciles")
    save(fig, output, "reliability.png")

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    fig.subplots_adjust(left=.13, right=.96, top=.89, bottom=.22)
    for model, (label, color, marker) in MODELS.items():
        source_model = "constant" if model == "aggregate_with_count" else model
        arm = "reference" if model == "aggregate_with_count" else "candidate"
        rows = [row for row in risk if row["session"] == "equal_date" and row["model"] == source_model]
        ax.plot([r["actual"] for r in rows], [r[arm + "_brier"] for r in rows],
                marker=marker, color=color, label=label, linewidth=1.35, markersize=4)
    ax.set(xlim=(.20, 1.025), xlabel="Mean retained coverage across held dates",
           ylabel="Mean held-date Brier loss", title="Risk versus coverage on common retained keys")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(color="#e2e6eb", linewidth=.7)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    footer(fig, "Rows ranked by aggregate + count confidence within date · boundary ties retained")
    save(fig, output, "risk_coverage.png")
