#!/usr/bin/env python3
"""Build final-report figures from measured held-out ManiSkill outputs."""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "temporal_trial_new"
MODELS = json.loads((OUT / "prediction_metrics.json").read_text())
COLORS = {"current": "#5B6B7A", "temporal": "#11A9B7",
          "temporal_rich": "#3675BB", "temporal_large": "#D8872B"}
LABELS = {"current": "Current", "temporal": "Temporal\n21 features",
          "temporal_rich": "Temporal-rich\n35 features",
          "temporal_large": "Temporal-large\n35 features"}


def performance():
    keys = list(MODELS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), constrained_layout=True)
    metrics_left = ["auroc", "auprc", "f1"]
    x = np.arange(len(metrics_left))
    width = 0.18
    for i, key in enumerate(keys):
        vals = [MODELS[key]["test"][m] for m in metrics_left]
        axes[0].bar(x + (i - 1.5) * width, vals, width, color=COLORS[key], label=LABELS[key].replace("\n", " "))
        if key == "current":
            ci = MODELS[key]["test_episode_bootstrap_95_ci"]["auroc"]
            axes[0].errorbar(x[0] + (i - 1.5) * width, vals[0],
                             yerr=[[vals[0] - ci["lower_95"]], [ci["upper_95"] - vals[0]]],
                             color="#202b36", capsize=3, lw=1.2)
        if key == "temporal":
            ci = MODELS[key]["test_episode_bootstrap_95_ci"]["auroc"]
            axes[0].errorbar(x[0] + (i - 1.5) * width, vals[0],
                             yerr=[[vals[0] - ci["lower_95"]], [ci["upper_95"] - vals[0]]],
                             color="#202b36", capsize=3, lw=1.2)
    axes[0].set_xticks(x, ["AUROC", "AUPRC", "F1"])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Higher is better")
    axes[0].set_title("Discrimination and classification")
    axes[0].grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")

    metrics_right = ["brier", "ece_10_equal_width"]
    x = np.arange(len(metrics_right))
    for i, key in enumerate(keys):
        vals = [MODELS[key]["test"][m] for m in metrics_right]
        axes[1].bar(x + (i - 1.5) * width, vals, width, color=COLORS[key])
    axes[1].set_xticks(x, ["Brier score", "ECE (10 bins)"])
    axes[1].set_ylim(0, .26)
    axes[1].set_ylabel("Lower is better")
    axes[1].set_title("Probability quality")
    axes[1].grid(axis="y", alpha=.2)
    fig.suptitle("Held-out results • 100 episodes • 9 failures • 617 correlated windows", fontsize=14)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"model_comparison.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def risk_example():
    from experiment import dataset
    records = np.load(ROOT / "results" / "test_new.npz", allow_pickle=True)["records"].tolist()
    by_seed = {int(r["seed"]): r for r in records}
    series = {}
    for key in ("current", "temporal"):
        model = joblib.load(OUT / f"{key}.joblib")
        threshold = MODELS[key]["test"]["f1_threshold_from_validation"]
        for seed in (700009, 700029):
            X, _, _ = dataset([by_seed[seed]], key)
            p = model.predict_proba(X)[:, list(model.classes_).index(1)]
            series[(key, seed)] = (p, threshold)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), sharey=True, constrained_layout=True)
    for ax, seed, title in [(axes[0], 700009, "Failed episode • seed 700009"),
                            (axes[1], 700029, "Successful episode • seed 700029")]:
        for key in ("current", "temporal"):
            p, th = series[(key, seed)]
            steps = np.arange(5, 5 + len(p))
            label = f"{LABELS[key].split(chr(10))[0]} (τ={th:.3g})"
            ax.plot(steps, p, color=COLORS[key], lw=2, label=label)
            ax.axhline(th, color=COLORS[key], lw=1, ls="--", alpha=.55)
        ax.set_title(title)
        ax.set_xlabel("Controller step (scored window starts at 5)")
        ax.set_xlim(5, 29)
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Predicted eventual episode non-success")
    axes[0].set_ylim(0, 1)
    fig.suptitle("Example risk traces on new held-out seeds • thresholds fit on validation windows")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"risk_trace_examples.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    boxes = [
        (0.25, "Noisy pose\nobservation", "7 state features"),
        (2.45, "History window", "L = 6 steps"),
        (4.65, "Temporal features", "trend • variability\nvelocity • acceleration"),
        (7.0, "Risk classifier", "MLP • logistic\nRandom Forest"),
        (9.15, "Risk score", "validation-tuned\nthreshold"),
    ]
    for x, title, sub in boxes:
        ax.add_patch(plt.Rectangle((x, 1.0), 1.6, 1.35, fc="#eaf3f7", ec="#2a637d", lw=1.5, joinstyle="round"))
        ax.text(x + .8, 1.85, title, ha="center", va="center", fontsize=11, weight="bold", color="#163d53")
        ax.text(x + .8, 1.28, sub, ha="center", va="center", fontsize=8.5, color="#36576b")
    for x in (1.9, 4.1, 6.3, 8.75):
        ax.annotate("", xy=(x + .45, 1.67), xytext=(x, 1.67), arrowprops=dict(arrowstyle="->", lw=1.7, color="#11a9b7"))
    ax.text(5.5, .38, "Offline train/validation/test splits are episode-disjoint; interventions were not tested on the new split.",
            ha="center", color="#566b78", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"method_pipeline.{ext}", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    performance()
    risk_example()
    pipeline()
    print("Wrote final-report figures to", OUT)
