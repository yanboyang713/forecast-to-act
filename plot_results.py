#!/usr/bin/env python3
"""Create milestone figures and LaTeX tables from genuine experiment outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    return json.loads(Path(path).read_text())


def save(fig, out, stem):
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="results/figures")
    args = parser.parse_args()
    root, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred = load(root / "models/prediction_metrics.json")
    validation = load(root / "val_rollout/decision_metrics.json")
    physics = load(root / "FINAL_REAL_PHYSICS_REPORT.json")
    decisions = physics["held_out_closed_loop"]
    selection = load(root / "selected_thresholds.json")

    names = ["current", "temporal"]
    colors = ["#3b6fb6", "#df8f2d"]
    fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.8))
    metrics = [("auroc", "AUROC", ".5 chance"),
               ("auprc", "AUPRC", "window prevalence"),
               ("brier", "Brier score", None),
               ("ece_10_equal_width", "ECE (10 bins)", None)]
    prevalence = pred["current"]["test"]["failure_fraction"]
    for ax, (key, title, baseline_label) in zip(axes, metrics):
        vals = [pred[n]["test"][key] for n in names]
        cis = [pred[n]["test_episode_bootstrap_95_ci"][key] for n in names]
        yerr = np.array([[v - ci["lower_95"] for v, ci in zip(vals, cis)],
                         [ci["upper_95"] - v for v, ci in zip(vals, cis)]])
        ax.bar([0, 1], vals, color=colors, width=0.62, yerr=yerr,
               capsize=2, error_kw={"linewidth": 0.8})
        ax.set_xticks([0, 1], ["Current state", "Temporal"])
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        for i, val in enumerate(vals):
            ax.text(i, min(0.97, cis[i]["upper_95"] + 0.02), f"{val:.3f}",
                    ha="center", va="bottom", fontsize=8)
        if key == "auroc":
            ax.axhline(0.5, color="black", linestyle="--", linewidth=0.8, label="chance")
            ax.legend(frameon=False, fontsize=7, loc="lower right")
        if key == "auprc":
            ax.axhline(prevalence, color="black", linestyle="--", linewidth=0.8,
                       label=f"prevalence {prevalence:.3f}")
            ax.legend(frameon=False, fontsize=7, loc="lower right")
    axes[0].set_ylabel("Score")
    fig.suptitle("Held-out episode prediction (95% episode-bootstrap intervals)", y=1.03, fontsize=10)
    fig.tight_layout()
    save(fig, out, "prediction_metrics")

    warning = {n: pred[n]["test_early_warning"] for n in names}
    detection = [warning[n]["detection_fraction"] * 100 for n in names]
    lead = [warning[n]["median_lead_time_steps"] for n in names]
    false_alert = [warning[n]["false_alert_episode_rate"] * 100 for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.8))
    warning_metrics = [(detection, "Failed episodes alerted", "%"),
                       (lead, "Median lead to timeout", "steps"),
                       (false_alert, "Successful episodes with alert", "%")]
    for ax, (vals, title, unit) in zip(axes, warning_metrics):
        ax.bar([0, 1], vals, color=colors, width=0.62)
        ax.set_xticks([0, 1], ["Current state", "Temporal"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ymax = max(vals) * 1.35 if max(vals) else 1
        ax.set_ylim(0, max(ymax, 10))
        for i, val in enumerate(vals):
            ax.text(i, val + max(ymax, 10) * 0.03, f"{val:.1f}{unit}",
                    ha="center", va="bottom", fontsize=8)
    fig.suptitle("First risk alert before 50-step timeout (F1 cutoffs from validation)",
                 y=1.03, fontsize=9)
    fig.tight_layout()
    save(fig, out, "early_warning")

    # Show the validation-selected policy (none for both models here) and the
    # lowest-cost nonzero threshold for each model as a secondary test comparison.
    candidates = []
    for name, label in [("current", "Current model"), ("temporal", "Temporal model")]:
        chosen = selection["selected"][name]
        if chosen["policy"] == "no_intervention":
            continue
        candidates.append((chosen["policy"], label + " (selected)"))
    for name, label in [("current", "Current model"), ("temporal", "Temporal model")]:
        opts = [(k, v) for k, v in validation.items()
                if k.startswith(name + "_tau_")]
        best = min(opts, key=lambda kv: (kv[1]["illustrative_cost"], -kv[1]["success_rate"]))[0]
        candidates.append((best, label + " (threshold candidate)"))
    policies = [("no_intervention", "No intervention")] + candidates
    labels = []
    for key, label in policies:
        if key == "no_intervention":
            labels.append("No intervention")
        else:
            mode = "Current" if key.startswith("current") else "Temporal"
            tau = key.rsplit("_", 1)[1]
            labels.append(f"{mode}, $\\tau={tau}$")
    rates = [decisions[x[0]]["success_rate"] * 100 for x in policies]
    freqs = [decisions[x[0]]["mean_interventions"] for x in policies]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    x = np.arange(len(labels))
    success_intervals = [decisions[k]["success_rate_wilson_95"] for k, _ in policies]
    success_yerr = np.array([
        [v - ci[0] * 100 for v, ci in zip(rates, success_intervals)],
        [ci[1] * 100 - v for v, ci in zip(rates, success_intervals)],
    ])
    axes[0].bar(x, rates, color=["#777777"] + colors, width=0.68,
                yerr=success_yerr, capsize=2, error_kw={"linewidth": 0.8})
    axes[0].set_ylabel("Task success (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Closed-loop PushCube (60 seeds)")
    axes[1].bar(x, freqs, color=["#777777"] + colors, width=0.68)
    axes[1].set_ylabel("Interventions per episode")
    axes[1].set_title("Intervention frequency")
    for ax, vals in zip(axes, [rates, freqs]):
        ax.set_xticks(x, labels, rotation=18, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        for i, val in enumerate(vals):
            ax.text(i, val + (1.3 if ax is axes[0] else 0.025),
                    f"{val:.1f}" if ax is axes[0] else f"{val:.2f}",
                    ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    save(fig, out, "closed_loop_outcomes")

    bins = sorted(float(x) for x in physics["datasets"]["test"]["by_noise"])
    test_rate_rows = [physics["datasets"]["test"]["by_noise"][str(x)] for x in bins]
    test_rates = [row["success_rate"] * 100 for row in test_rate_rows]
    counts = [row["episodes"] for row in test_rate_rows]
    test_cis = [row["success_rate_wilson_95"] for row in test_rate_rows]
    fig, ax = plt.subplots(figsize=(5.1, 3.0))
    test_yerr = np.array([[v - ci[0] * 100 for v, ci in zip(test_rates, test_cis)],
                          [ci[1] * 100 - v for v, ci in zip(test_rates, test_cis)]])
    ax.errorbar(np.asarray(bins) * 1000, test_rates, yerr=test_yerr,
                marker="o", color="#3b6fb6", capsize=2, linewidth=1.4)
    for j, (xval, yval, n) in enumerate(zip(np.asarray(bins) * 1000, test_rates, counts)):
        lift = 13 if j == 1 else 5
        ax.text(xval, yval + lift, f"{yval:.0f}% (n={n})",
                ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Controller observation noise (mm, per episode)")
    ax.set_ylabel("Baseline task success (%)")
    ax.set_ylim(0, 125)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save(fig, out, "test_success_by_noise")

    pm = {n: pred[n]["test"] for n in names}
    ds = physics["datasets"]
    task_values = tuple(v for k in ("train", "val", "test") for v in (
        ds[k]["episodes"], ds[k]["successes"], ds[k]["failures"],
        100 * ds[k]["success_rate"], ds[k]["mean_steps"], ds[k]["median_steps"]))
    prediction_values = (
        pm["current"]["auroc"], pm["current"]["auprc"], pm["current"]["f1"],
        pm["current"]["brier"], pm["current"]["ece_10_equal_width"],
        pm["temporal"]["auroc"], pm["temporal"]["auprc"], pm["temporal"]["f1"],
        pm["temporal"]["brier"], pm["temporal"]["ece_10_equal_width"])
    task_table = r"""\begin{table}[H]
\centering
\small
\caption{Measured ManiSkill PushCube results. Top: baseline outcomes on disjoint seed splits (length is mean/median control steps). Bottom: held-out prediction metrics; five test episodes failed. F1 thresholds were selected on validation windows; ECE uses 10 equal-width bins.}
\label{tab:task-success}
\begin{tabular}{lrrrrr}
\toprule
Split & Episodes & Successes & Failures & Success rate & Length \\
\midrule
Train & %d & %d & %d & %.1f\%% & %.1f/%.1f \\
Validation & %d & %d & %d & %.1f\%% & %.1f/%.1f \\
Test & %d & %d & %d & %.1f\%% & %.1f/%.1f \\
\bottomrule
\end{tabular}
\medskip
\begin{tabular}{lrrrrr}
\toprule
Model & AUROC & AUPRC & F1 & Brier & ECE \\
\midrule
Current-state MLP & %.3f & %.3f & %.3f & %.3f & %.3f \\
Temporal-feature MLP & %.3f & %.3f & %.3f & %.3f & %.3f \\
\bottomrule
\end{tabular}
\end{table}
""" % (task_values + prediction_values)
    decision_rows = [("No intervention", "no_intervention")]
    for name, label in [("current", "Current-state MLP"), ("temporal", "Temporal-feature MLP")]:
        opts = [(k, v) for k, v in validation.items() if k.startswith(name + "_tau_")]
        best = min(opts, key=lambda kv: (kv[1]["illustrative_cost"],
                                         -kv[1]["success_rate"]))[0]
        tau = best.rsplit("_", 1)[1]
        decision_rows.append((f"{label}, $\\tau={tau}$", best))
    dec_table = r"""\begin{table}[H]
\centering
\small
\caption{Held-out closed-loop task outcomes on 60 matched reset seeds. Threshold rows are the lowest-cost intervention-only candidates on validation; comparing against no intervention selected no intervention for both models. Cost weights are illustrative.}
\label{tab:decisions}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Policy & Successes/episodes & Success $\uparrow$ & Interventions/episode $\downarrow$ & Mean steps & Cost \\
\midrule
"""
    for label, key in decision_rows:
        d = decisions[key]
        dec_table += (f"{label} & {d['successes']}/{d['episodes']} & "
                      f"{100*d['success_rate']:.1f}\\% & {d['mean_interventions']:.2f} & "
                      f"{d['mean_steps']:.2f} & {d['illustrative_cost']:.3f} "
                      + r"\\" + "\n")
    dec_table += r"""\bottomrule
\end{tabular}
}
\end{table}
"""
    (root / "results_tables.tex").write_text(task_table + "\n" + dec_table)
    print("Figures:", out)
    print("LaTeX tables:", root / "results_tables.tex")


if __name__ == "__main__":
    main()
