"""Build shared presentation assets from saved full results, without simulation.

The manifest records plotted values and checksums. Only the full study is
accepted, so quick outputs cannot silently replace presentation evidence.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mab_project.plotting import COLORS, save, style
from mab_project.statistics import mc_summary, wilson
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

POLICIES = ["Random", "Fixed epsilon=0.10", "UCB1", "Thompson Sampling"]
LABELS = ["Random", r"$\epsilon$-greedy (0.10)", "UCB1", "Thompson Sampling"]
ARMS = [71, 74, 16, 76, 53, 37, 47, 60]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_record(record):
    assert record["runs"] == 500 and record["horizon"] == 100000
    assert record["summary_unit"] == "independent_simulation_run"
    raw = np.asarray(record["replicate_final"]["regret"])
    for key, value in mc_summary(raw).items():
        np.testing.assert_allclose(record["final"]["regret"][key], value)
    counts = np.asarray(record["replicate_final"]["counts"])
    p = np.asarray(record["probabilities"])
    np.testing.assert_allclose(counts @ (p.max() - p), raw, atol=1e-7)
    np.testing.assert_array_equal(counts.sum(axis=1), record["horizon"])
    np.testing.assert_allclose(record["curves"]["regret"]["mean"][-1], raw.mean())
    curve = {k: np.asarray(v) for k, v in record["curves"]["regret"].items()}
    np.testing.assert_allclose(curve["se"], curve["sd"] / np.sqrt(500))
    half = t.ppf(.975, 499) * curve["se"]
    np.testing.assert_allclose(curve["mean"] - curve["low"], half, atol=1e-12)
    np.testing.assert_allclose(curve["high"] - curve["mean"], half, atol=1e-12)


def run(profile="full"):
    if profile != "full":
        raise ValueError("The presentation requires the saved full study")
    base = ROOT / "results/data/full"
    e1, e2 = [json.loads((base / f"{e}.json").read_text()) for e in ("E1", "E2")]
    env = json.loads((ROOT / "data/processed/environment.json").read_text())
    ctr = pd.read_csv(ROOT / "data/processed/selected_arms.csv")
    assert ctr.item_id.tolist() == env["arm_ids"] == ARMS
    assert env["campaign"] == "all" and env["position"] == 2
    assert env["selection"]["logging_policy"] == "random"
    np.testing.assert_allclose(ctr.clicks / ctr.impressions, ctr.ctr, rtol=1e-12)
    np.testing.assert_allclose(ctr.ctr, env["probabilities"], rtol=1e-12)
    lo, hi = wilson(ctr.clicks.to_numpy(), ctr.impressions.to_numpy())
    np.testing.assert_allclose(lo, ctr.ctr_low)
    np.testing.assert_allclose(hi, ctr.ctr_high)
    main = e1["records"]["eight_obd_arms"]
    fixed = sorted(
        (r for r in e2["records"]["eight_obd_arms"].values() if r["spec"]["kind"] == "fixed"),
        key=lambda r: r["spec"]["epsilon"],
    )
    for experiment in (e1, e2):
        np.testing.assert_allclose(experiment["metadata"]["environment"]["probabilities"], ctr.ctr)
        for record in experiment["records"]["eight_obd_arms"].values():
            validate_record(record)

    out = ROOT / "presentation/figures"
    style()
    plt.rcParams.update({"font.size": 14, "legend.fontsize": 11.5,
                         "axes.labelcolor": "#18344b", "text.color": "#18344b"})
    fig, ax = plt.subplots(figsize=(5.6, 3.5), layout="constrained")
    curves = {}
    for name, label, ls in zip(POLICIES, LABELS, ["--", "-.", "-", "-"]):
        r = main[name]
        x = np.asarray(r["rounds"])
        s = r["curves"]["regret"]
        ax.plot(x, s["mean"], label=label, color=COLORS[name], ls=ls, lw=2.3)
        ax.fill_between(x, s["low"], s["high"], color=COLORS[name], alpha=.16, lw=0)
        curves[name] = {"rounds": r["rounds"], **s}
    ax.set(xlabel="Simulation rounds", ylabel="Mean cumulative pseudo-regret",
           xlim=(0, 100000), ylim=(0, 680), xticks=np.arange(0, 100001, 20000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if x == 0 else f"{x/1000:g}k"))
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=.95)
    save(fig, out, "main_regret")

    y = np.array([r["final"]["regret"]["mean"] for r in fixed])
    low = np.array([r["final"]["regret"]["low"] for r in fixed])
    high = np.array([r["final"]["regret"]["high"] for r in fixed])
    # Preserve both sides separately if future intervals become asymmetric.
    err = np.vstack([y - low, high - y])
    assert np.all(err >= 0)
    fig, ax = plt.subplots(figsize=(5.6, 3.5), layout="constrained")
    ax.bar(np.arange(len(fixed)), y, yerr=err, capsize=4.5, color="#007f86",
           error_kw={"ecolor": "black", "elinewidth": 1.5, "capthick": 1.5})
    ax.set(xticks=np.arange(len(fixed)),
           xticklabels=[f"{r['spec']['epsilon']:g}" for r in fixed],
           xlabel=r"Exploration probability $\epsilon$", ylabel="Mean final pseudo-regret",
           ylim=(0, 480))
    ax.xaxis.grid(False)
    save(fig, out, "epsilon_sensitivity")

    p = ctr.ctr.to_numpy() * 100
    fig, ax = plt.subplots(figsize=(5.6, 3.5), layout="constrained")
    ax.bar(np.arange(len(ctr)), p, yerr=100 * np.vstack([ctr.ctr-lo, hi-ctr.ctr]),
           color=["#18344b" if i == env["best_arm"] else "#007f86" for i in ARMS],
           capsize=3.3, error_kw={"ecolor": "black", "elinewidth": 1.2})
    ax.set(xticks=np.arange(len(ctr)), xticklabels=ctr.item_id,
           xlabel="Item ID", ylabel="Empirical CTR (%)", ylim=(0, 1.42))
    ax.xaxis.grid(False)
    save(fig, out, "eight_arm_ctr")

    rows = [r"\begingroup", r"\small", r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{@{}lr@{}}", r"\toprule", r"Policy & Mean $R_T$ \\", r"\midrule"]
    tex_labels = ["Random", r"$\epsilon$-greedy (0.10)", "UCB1", "Thompson Sampling"]
    for name, label in zip(POLICIES, tex_labels):
        rows.append(f"{label} & {main[name]['final']['regret']['mean']:.1f} " + r"\\")
    rows += [r"\bottomrule", r"\end{tabular}", r"\endgroup"]
    tex = ROOT / "presentation/tex"
    tex.mkdir(parents=True, exist_ok=True)
    (tex / "results_table.tex").write_text("\n".join(rows) + "\n")
    (tex / "experiment_settings.tex").write_text(
        "\\newcommand{\\experimentHorizon}{100,000}\n"
        "\\newcommand{\\experimentRuns}{500}\n"
        f"\\newcommand{{\\highestFittedCTR}}{{{p.max():.4f}}}\n")
    source_paths = [base / "E1.json", base / "E2.json",
                    ROOT / "data/processed/selected_arms.csv", ROOT / "data/processed/environment.json"]
    manifest = {
        "sources": {str(path.relative_to(ROOT)): digest(path) for path in source_paths},
        "runs": 500, "horizon": 100000,
        "interval": {"method": "approximate two-sided Student t confidence interval for mean",
                     "level": .95, "df": 499, "critical_value": float(t.ppf(.975, 499)),
                     "formula": "mean +/- t_0.975,499 * sample_sd(ddof=1) / sqrt(500)",
                     "scope": "pointwise; conditional on fixed fitted CTRs; no simultaneous coverage"},
        "main_final": {n: main[n]["final"]["regret"] for n in POLICIES},
        "main_curves": curves,
        "fixed_epsilon": [{"epsilon": r["spec"]["epsilon"], **r["final"]["regret"]} for r in fixed],
        "ctr": ctr.to_dict(orient="records"),
        "ctr_interval": "marginal approximate 95% Wilson score intervals, no selection adjustment",
        "presentation_uses": "the saved full-study figures, table, and settings files",
    }
    (ROOT / "presentation/asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Verified full E1/E2 records and CTRs; generated three shared figures, table, settings, and manifest.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["full"], default="full")
    run(parser.parse_args().profile)
