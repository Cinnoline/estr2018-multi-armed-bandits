"""Publication figures generated exclusively from executed experiment records."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#85929e", "#d55e00", "#a676b6", "#0072b2", "#009e73"]
NAMES = ["Random", "Fixed epsilon=0.10", "Decreasing epsilon (c=10)", "UCB1", "Thompson Sampling"]
LABELS = ["Random", r"Fixed $\epsilon=0.10$", r"Decreasing $\epsilon$, $c=10$", "UCB1", "Thompson sampling"]


def setup():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.18, "axes.axisbelow": True,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": "tight"})


def save(fig, directory, name):
    for suffix in ["pdf", "png", "svg"]:
        fig.savefig(Path(directory) / f"{name}.{suffix}", dpi=180)
    plt.close(fig)


def curve(ax, x, stat, label, color, band=True):
    ax.plot(x, stat["mean"], label=label, color=color, lw=1.8)
    if band:
        ax.fill_between(x, stat["low"], stat["high"], color=color, alpha=0.16, linewidth=0)


def make_figures(data, directory):
    setup()
    Path(directory).mkdir(parents=True, exist_ok=True)
    main = data["main"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for name, label, color in zip(NAMES, LABELS, COLORS):
        r = main[name]
        curve(axs[0], r["rounds"], r["curves"]["regret"], label, color)
        if name != "Random":
            curve(axs[1], r["rounds"], r["curves"]["regret"], label, color)
    axs[0].set(title="All exploration strategies", xlabel="Round", ylabel="Mean cumulative pseudo-regret")
    axs[1].set(title="Learning strategies (detail)", xlabel="Round", ylabel="Mean cumulative pseudo-regret")
    axs[0].legend(fontsize=8); axs[1].legend(fontsize=8)
    save(fig, directory, "main_regret")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for name, label, color in zip(NAMES, LABELS, COLORS):
        r = main[name]
        curve(axs[0], r["rounds"], r["curves"]["reward"], label, color)
        stats = r["block_optimal"]
        curve(axs[1], r["block_rounds"], {f: [s[f] for s in stats] for f in ["mean", "low", "high"]}, label, color)
    axs[0].axhline(max(next(iter(main.values()))["means"]), color="black", ls=":", lw=1, label="Optimal mean")
    axs[0].set(xlabel="Round", ylabel="Mean observed reward through round t", ylim=(0.3, 0.63))
    axs[1].set(xlabel="Round (end of disjoint window)", ylabel="Optimal-arm choice probability\n(averaged within each window)", ylim=(0, 1.03))
    axs[0].legend(fontsize=8); axs[1].legend(fontsize=8)
    save(fig, directory, "learning_metrics")

    fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    x = np.arange(4)
    width = 0.16
    for j, (name, label, color) in enumerate(zip(NAMES, LABELS, COLORS)):
        s = main[name]["final"]["arm_frequencies"]
        ax.bar(x + (j - 2) * width, s["mean"], width, label=label, color=color,
               yerr=np.array(s["high"]) - np.array(s["mean"]), capsize=2)
    ax.set(xticks=x, xticklabels=[f"Arm {i+1}\nmean={m:.1f}" for i, m in enumerate(next(iter(main.values()))["means"])],
           ylabel="Fraction of all selections", ylim=(0, 1))
    ax.legend(fontsize=8, ncol=2)
    save(fig, directory, "arm_allocation")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    gaps = [float(g) for g in data["gap"]]
    for name, label, color in zip(NAMES, LABELS, COLORS):
        rs = [data["gap"][str(g)][name] for g in gaps]
        for ax, metric in zip(axs, ["regret", "late_optimal"]):
            if name == "Random" and metric == "regret":
                continue  # Its scale obscures learning policies; the CSV retains it.
            means = np.array([r["final"][metric]["mean"] for r in rs])
            errors = np.array([r["final"][metric]["high"] - r["final"][metric]["mean"] for r in rs])
            ax.errorbar(gaps, means, yerr=errors, label=label, color=color, marker="o", capsize=3, lw=1.5)
    axs[0].set(xlabel="Gap between the two arms", ylabel="Final cumulative pseudo-regret", title="Learning policies")
    axs[1].set(xlabel="Gap between the two arms", ylabel="Optimal-arm fraction in final 10%", ylim=(0.4, 1.03))
    axs[0].legend(fontsize=8); axs[1].legend(fontsize=8)
    save(fig, directory, "gap_sensitivity")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    sens = data["sensitivity"]
    for ax, kind in zip(axs, ["fixed", "decreasing"]):
        for j, (name, r) in enumerate((n, r) for n, r in sens.items() if r["spec"]["kind"] == kind):
            curve(ax, r["rounds"], r["curves"]["regret"], name, plt.get_cmap("viridis")(0.15 + j * 0.2))
        ax.set(xlabel="Round", ylabel="Mean cumulative pseudo-regret",
               title="Fixed exploration" if kind == "fixed" else r"Decreasing $\epsilon_t=\min(1,cK/t)$")
        ax.legend(fontsize=8)
    save(fig, directory, "parameter_sensitivity")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for name, label, color in zip(NAMES[1:], LABELS[1:], COLORS[1:]):
        r = main[name]; ts = np.array(r["rounds"]); s = r["curves"]["regret"]
        axs[0].plot(ts, np.array(s["mean"]) / ts, color=color, label=label)
        axs[1].plot(ts[ts >= 100], np.array(s["mean"])[ts >= 100] / np.log(ts[ts >= 100]), color=color, label=label)
    axs[0].set(xlabel="Round (log scale)", ylabel="Mean pseudo-regret / T", xscale="log")
    axs[1].set(xlabel="Round (log scale)", ylabel="Mean pseudo-regret / log(T)", xscale="log")
    axs[0].legend(fontsize=8); axs[1].legend(fontsize=8)
    save(fig, directory, "horizon_sensitivity")

    fig, ax = plt.subplots(figsize=(6.4, 3.5), constrained_layout=True)
    records = data["concentration"]
    n = np.array([r["n"] for r in records]); empirical = np.array([r["empirical"] for r in records])
    ax.errorbar(n, empirical, yerr=[empirical - [r["low"] for r in records], [r["high"] for r in records] - empirical],
                fmt="o", color="#0072b2", capsize=3, label="Monte Carlo (95% Wilson intervals)")
    ax.plot(n, [r["exact"] for r in records], "-", color="#009e73", label="Exact binomial probability")
    ax.plot(n, [r["hoeffding"] for r in records], "--", color="#d55e00", label="Hoeffding upper bound")
    for record in records:
        if record["deviations"] == 0:
            ax.plot(record["n"], record["high"], marker="v", color="#0072b2")
            ax.annotate("0 observed; upper interval endpoint", (record["n"], record["high"]),
                        xytext=(-180, -15), textcoords="offset points", fontsize=7, color="#0072b2")
    ax.set(xlabel="Fixed i.i.d. sample size n", ylabel=r"Probability of $|\hat\mu_n-0.5|\geq 0.1$", yscale="log", ylim=(1e-6, 1.3))
    ax.legend(fontsize=8)
    save(fig, directory, "hoeffding_concentration")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    ks = list(map(int, data["arms"]))
    for name, label, color in zip(NAMES, LABELS, COLORS):
        rs = [data["arms"][str(k)][name] for k in ks]
        for ax, metric in zip(axs, ["regret", "late_optimal"]):
            y = [r["final"][metric]["mean"] for r in rs]
            err = [r["final"][metric]["high"] - r["final"][metric]["mean"] for r in rs]
            ax.errorbar(ks, y, yerr=err, color=color, label=label, marker="o", capsize=3)
    axs[0].set(xlabel="Number of arms K", ylabel="Final cumulative pseudo-regret", xticks=ks)
    axs[1].set(xlabel="Number of arms K", ylabel="Optimal-arm fraction in final 10%", xticks=ks, ylim=(0, 1.03))
    axs[0].legend(fontsize=8); axs[1].legend(fontsize=8)
    save(fig, directory, "number_of_arms")

    # Compact report figures use fewer series and final-size typography.
    fig, ax = plt.subplots(figsize=(6.4, 2.4), constrained_layout=True)
    for name, label, color in zip(NAMES[1:], LABELS[1:], COLORS[1:]):
        r = main[name]
        curve(ax, r["rounds"], r["curves"]["regret"], label, color)
    ax.set(xlabel="Round", ylabel="Mean cumulative pseudo-regret")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    save(fig, directory, "report_regret")

    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5), constrained_layout=True)
    for name, label, color in zip(NAMES[3:], LABELS[3:], COLORS[3:]):
        rs = [data["gap"][str(g)][name] for g in gaps]
        for ax, metric in zip(axs, ["regret", "late_optimal"]):
            y = [r["final"][metric]["mean"] for r in rs]
            err = [r["final"][metric]["high"] - r["final"][metric]["mean"] for r in rs]
            ax.errorbar(gaps, y, yerr=err, label=label, color=color, marker="o", capsize=3)
    axs[0].set(xlabel="Reward gap", ylabel="Final mean pseudo-regret", ylim=(0, 145))
    axs[1].set(xlabel="Reward gap", ylabel="Late optimal-arm fraction", ylim=(0.6, 1.02))
    for ax in axs:
        ax.set_xticks([0.02, 0.1, 0.2]); ax.legend(fontsize=8)
    save(fig, directory, "report_gap")
