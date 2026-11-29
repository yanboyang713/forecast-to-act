#!/usr/bin/env python3
"""Tune model-specific episode diagnostic cutoffs on validation shadow scores.

Thresholds are selected by episode-level F1 on validation no-intervention
rollouts: an episode is flagged when any scored step reaches the cutoff. The
locked cutoffs are then summarized on the separate test no-intervention arm.
This is a diagnostic analysis, not intervention-policy threshold selection.
"""

import argparse
import json
from pathlib import Path


MODELS = [
    "current", "temporal", "temporal_rich", "temporal_large",
    "logistic_current", "logistic_temporal", "random_forest_temporal",
    "random_forest_rich", "arma",
]


def load_shadow(run_dir: Path):
    episodes = [json.loads(line) for line in (run_dir / "episode_results.jsonl").read_text().splitlines() if line]
    labels = {
        int(row["seed"]): int(not row["success"])
        for row in episodes if row["policy"] == "no_intervention"
    }
    scores = {seed: {model: [] for model in MODELS} for seed in labels}
    per_step = {}
    for line in (run_dir / "decision_log.jsonl").read_text().splitlines():
        if not line:
            continue
        row = json.loads(line)
        if row["policy"] != "no_intervention" or not row.get("eligible"):
            continue
        seed = int(row["seed"])
        risks = row.get("shadow_raw_risks", {})
        per_step[(seed, int(row["t"]))] = risks
        for model in MODELS:
            value = risks.get(model)
            if value is not None:
                scores[seed][model].append(float(value))
    maxima = {
        seed: {model: max(values) if values else None for model, values in model_scores.items()}
        for seed, model_scores in scores.items()
    }
    return labels, maxima, per_step


def binary_metrics(labels, predictions):
    tp = sum(labels[s] == 1 and predictions[s] == 1 for s in labels)
    fp = sum(labels[s] == 0 and predictions[s] == 1 for s in labels)
    fn = sum(labels[s] == 1 and predictions[s] == 0 for s in labels)
    tn = sum(labels[s] == 0 and predictions[s] == 0 for s in labels)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "specificity": specificity, "f1": f1}


def predictions(maxima, model, threshold):
    return {
        seed: int(values[model] is not None and values[model] >= threshold)
        for seed, values in maxima.items()
    }


def disagreement(per_step, thresholds):
    disagreements = 0
    n = 0
    votes_by_model = {model: 0 for model in MODELS}
    for risks in per_step.values():
        votes = []
        for model in MODELS:
            value = risks.get(model)
            vote = bool(value is not None and float(value) >= thresholds[model])
            votes.append(vote)
            votes_by_model[model] += int(vote)
        disagreements += int(any(votes) and not all(votes))
        n += 1
    return {
        "shared_state_steps": n,
        "different_action_rate": disagreements / n if n else None,
        "states_with_disagreement": disagreements,
        "intervene_votes_by_model": votes_by_model,
    }


def episode_alert_overlap(maxima, thresholds):
    alert_sets = {
        model: {
            seed for seed, model_scores in maxima.items()
            if model_scores[model] is not None and model_scores[model] >= thresholds[model]
        }
        for model in MODELS
    }
    pairwise = []
    for i, left in enumerate(MODELS):
        for right in MODELS[i + 1:]:
            union = alert_sets[left] | alert_sets[right]
            if union:
                pairwise.append(len(alert_sets[left] & alert_sets[right]) / len(union))
    common = set.intersection(*alert_sets.values()) if alert_sets else set()
    union = set.union(*alert_sets.values()) if alert_sets else set()
    return {
        "episodes_flagged_by_model": {model: len(alert_sets[model]) for model in MODELS},
        "episode_alert_intersection": len(common),
        "episode_alert_union": len(union),
        "pairwise_episode_alert_jaccard_min": min(pairwise) if pairwise else None,
        "pairwise_episode_alert_jaccard_max": max(pairwise) if pairwise else None,
        "definition": "flag an episode if any eligible no-intervention score crosses that model's cutoff",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=float, default=0.01)
    args = parser.parse_args()

    val_labels, val_maxima, _ = load_shadow(args.validation)
    test_labels, test_maxima, test_steps = load_shadow(args.test)
    grid = [round(i * args.step, 10) for i in range(round(1 / args.step) + 1)]
    model_results = {}
    selected_thresholds = {}

    for model in MODELS:
        eligible_val = {seed: label for seed, label in val_labels.items() if val_maxima[seed][model] is not None}
        candidates = []
        for threshold in grid:
            pred = predictions(val_maxima, model, threshold)
            metrics = binary_metrics(eligible_val, pred)
            candidates.append((metrics["f1"], metrics["specificity"], -abs(threshold - 0.5), threshold, metrics))
        _, _, _, threshold, val_metrics = max(candidates)
        selected_thresholds[model] = threshold

        eligible_test = {seed: label for seed, label in test_labels.items() if test_maxima[seed][model] is not None}
        test_metrics = binary_metrics(eligible_test, predictions(test_maxima, model, threshold))
        fixed_half_metrics = binary_metrics(eligible_test, predictions(test_maxima, model, 0.5))
        model_results[model] = {
            "threshold_selected_on_validation": threshold,
            "validation_episodes": len(eligible_val),
            "validation_failures": sum(eligible_val.values()),
            "validation_f1_at_selected_threshold": val_metrics["f1"],
            "validation_counts_tp_fp_fn_tn": [val_metrics[k] for k in ("tp", "fp", "fn", "tn")],
            "test_episodes": len(eligible_test),
            "test_failures": sum(eligible_test.values()),
            "test_f1_at_locked_threshold": test_metrics["f1"],
            "test_counts_tp_fp_fn_tn": [test_metrics[k] for k in ("tp", "fp", "fn", "tn")],
            "test_episodes_flagged_at_locked_threshold": sum(predictions(test_maxima, model, threshold).values()),
            "test_f1_at_fixed_0_50": fixed_half_metrics["f1"],
            "test_episodes_flagged_at_fixed_0_50": sum(predictions(test_maxima, model, 0.5).values()),
        }

    result = {
        "selection_protocol": {
            "label": "eventual episode non-success in no-intervention simulator rollouts",
            "score_aggregation": "maximum online risk over eligible scored steps in each episode",
            "threshold_objective": "episode-level F1 on validation episodes",
            "threshold_grid": {"start": 0.0, "stop": 1.0, "step": args.step},
            "tie_break": "higher specificity, then threshold closest to 0.50",
            "test_use": "locked diagnostic evaluation only; no tuning on test outcomes",
            "not_policy_tuning": True,
        },
        "validation_episodes": len(val_labels),
        "validation_failures": sum(val_labels.values()),
        "test_episodes": len(test_labels),
        "test_failures": sum(test_labels.values()),
        "models": model_results,
        "test_shadow_vote_comparison": {
            "fixed_0_50": disagreement(test_steps, {model: 0.5 for model in MODELS}),
            "validation_tuned_model_specific_cutoffs": disagreement(test_steps, selected_thresholds),
        },
        "test_episode_alert_overlap": {
            "fixed_0_50": episode_alert_overlap(test_maxima, {model: 0.5 for model in MODELS}),
            "validation_tuned_model_specific_cutoffs": episode_alert_overlap(test_maxima, selected_thresholds),
        },
        "caveat": "Validation includes only 30 episodes, so selected cutoffs may be unstable. Test metrics are held out and must not be used to revise these thresholds.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
