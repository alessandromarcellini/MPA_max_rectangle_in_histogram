"""Plot the results of the experiments."""

import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
SHOWCASE = ["uniform_large", "increasing", "mountain", "power"]
LABELS = {"uniform_large": "uniform (random)", "increasing": "increasing",
          "mountain": "mountain", "power": "power (real)"}
COLORS = dict(zip(SHOWCASE, ["#257de0", "#f47230", "#00b894", "#f2a600"]))  # fixed color per dataset
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#999999"

LABELS["equal"] = "all equal"
COLORS["equal"] = "#ee7fac"

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRAY, "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
    "lines.linewidth": 1.5, "lines.markersize": 5, "legend.frameon": False,
    "savefig.bbox": "tight",
})

def save(fig, name):
    """Save the figure as PDF (for LaTeX) and PNG (for a quick look)."""
    fig.savefig(RESULTS / f"{name}.pdf")
    fig.savefig(RESULTS / f"{name}.png", dpi=200)
    plt.close(fig)

def plot_scaling():
    """Time vs n, one panel per algorithm and one line per dataset (shared log y axis)."""
    df = pd.read_csv(RESULTS / "scaling.csv")
    algos = [("time_mpc", "MPC on Spark"), ("time_stack", "monotonic stack"),
             ("time_dc", "divide and conquer")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, (col, title) in zip(axes, algos):
        for name in SHOWCASE:
            d = df[df.dataset == name].dropna(subset=[col])
            ax.plot(d.n, d[col], marker="o", color=COLORS[name], label=LABELS[name])
        ax.set(xscale="log", yscale="log", title=title, xlabel="n")
    axes[0].set_ylabel("time (s)")
    axes[0].legend()
    save(fig, "time_vs_n")


def plot_speedup():
    """Speedup T(1 core) / T(k cores) at fixed n, against the ideal line."""
    df = pd.read_csv(RESULTS / "speedup.csv")
    cores = sorted(df.cores.unique())
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot(cores, cores, linestyle="--", color=GRAY, label="ideal")
    for name in SHOWCASE + ["equal"]:
        d = df[df.dataset == name].sort_values("cores")
        t1 = d[d.cores == 1].time_mpc.iloc[0]
        ax.plot(d.cores, t1 / d.time_mpc, marker="o", color=COLORS[name], label=LABELS[name])
    ax.set(xlabel="cores", ylabel="speedup  T(1) / T(k)", xticks=cores,
           title=f"n = {df.n.iloc[0]:,}")
    ax.legend()
    save(fig, "speedup")


def plot_memory():
    """Largest inbox / (sqrt(n) ln n): a flat line means S = O(sqrt(n) log n)."""
    df = pd.read_csv(RESULTS / "memory.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for name in SHOWCASE:
        d = df[df.dataset == name]
        ax.plot(d.n, d.per_sqrt_n_log_n, marker="o", color=COLORS[name], label=LABELS[name])
    ax.set(xscale="log", xlabel="n", ylabel=r"max inbox / ($\sqrt{n}\,\ln n$)", ylim=(0, 4.2))
    ax.legend(loc="upper center", ncol=2)
    save(fig, "memory")


def plot_rounds():
    """Per step: wall time of the round on Spark against the local computation inside it."""
    df = pd.read_csv(RESULTS / "rounds.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True, sharey=True)
    w = 0.38
    for ax, name in zip(axes.flat, SHOWCASE):
        d = df[df.dataset == name]
        local = d.local_sum / d.cores              # work of all machines, spread over the cores
        ax.bar(d.step - 0.2, d.spark_time, w, color=BLUE, label="round on Spark")
        ax.bar(d.step + 0.2, local, w, color=ORANGE, label="local computation")
        ax.set(title=LABELS[name], xticks=d.step, yscale="log")
    for ax in axes[1]:
        ax.set_xlabel("step")
    for ax in axes[:, 0]:
        ax.set_ylabel("time (s)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2,
            bbox_to_anchor=(0.5, 1.0))
    save(fig, "rounds")

def plot_dc():
    """Rounds of divide and conquer over blocks against the 8 rounds of our algorithm."""
    df = pd.read_csv(RESULTS / "dc.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for name in SHOWCASE:
        d = df[df.dataset == name]
        ax.plot(d.n, d.rounds_dc, marker="o", color=COLORS[name], label=f"D&C, {LABELS[name]}")
    ns = sorted(df.n.unique())
    ax.plot(ns, [8] * len(ns), linestyle="--", color=GRAY, label="ours, every dataset")
    ax.set(xscale="log", yscale="log", xlabel="n", ylabel="rounds")
    ax.legend(fontsize=7)
    save(fig, "dc_rounds")

if __name__ == "__main__":
    for make in (plot_scaling, plot_speedup, plot_memory, plot_rounds, plot_dc):
        try:
            make()
            print("done:", make.__name__)
        except FileNotFoundError as e:
            print(f"skipped {make.__name__}: {Path(e.filename).name} not found")