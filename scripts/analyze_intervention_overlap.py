#!/usr/bin/env python3
"""Summarize active-policy trigger overlap and paired outcomes from JSONL logs."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import median


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    episode_rows = [json.loads(line) for line in (args.run / "episode_results.jsonl").read_text().splitlines() if line]
    decision_rows = [json.loads(line) for line in (args.run / "decision_log.jsonl").read_text().splitlines() if line]
    paired = json.loads((args.run / "paired_results.json").read_text())
    disagreements = json.loads((args.run / "shadow_decision_disagreements.json").read_text())

    baseline = {int(row["seed"]): bool(row["success"])
                for row in episode_rows if row["policy"] == "no_intervention"}
    active_policies = sorted({row["policy"] for row in episode_rows if row["policy"] != "no_intervention"})
    intervention_steps = {policy: {} for policy in active_policies}
    for row in decision_rows:
        policy = row["policy"]
        if policy in intervention_steps and row["action"] == "reapproach":
            intervention_steps[policy].setdefault(int(row["seed"]), []).append(int(row["t"]))

    intervention_sets = {policy: set(steps) for policy, steps in intervention_steps.items()}
    pairwise_jaccard = []
    for left, right in combinations(active_policies, 2):
        union = intervention_sets[left] | intervention_sets[right]
        score = len(intervention_sets[left] & intervention_sets[right]) / len(union) if union else 1.0
        pairwise_jaccard.append(score)

    policy_summary = {}
    for policy in active_policies:
        seeds = intervention_sets[policy]
        first_steps = [min(values) for values in intervention_steps[policy].values()]
        outcome = paired.get(policy, {})
        policy_summary[policy] = {
            "episodes_with_intervention": len(seeds),
            "baseline_failure_episodes_intervened": sum(not baseline[seed] for seed in seeds),
            "baseline_success_episodes_intervened": sum(baseline[seed] for seed in seeds),
            "median_first_intervention_step": median(first_steps) if first_steps else None,
            "rescued": outcome.get("rescued"),
            "harmed": outcome.get("harmed"),
        }

    union = set().union(*intervention_sets.values()) if intervention_sets else set()
    intersection = set.intersection(*intervention_sets.values()) if intervention_sets else set()
    result = {
        "run": str(args.run),
        "episodes": len(baseline),
        "baseline_failures": sum(not success for success in baseline.values()),
        "active_policy_count": len(active_policies),
        "active_policy_intervention_seed_union": len(union),
        "active_policy_intervention_seed_intersection": len(intersection),
        "pairwise_trigger_set_jaccard_min": min(pairwise_jaccard) if pairwise_jaccard else None,
        "pairwise_trigger_set_jaccard_max": max(pairwise_jaccard) if pairwise_jaccard else None,
        "same_state_shadow_vote_threshold": disagreements.get("threshold"),
        "same_state_shadow_vote_different_action_rate": disagreements.get("different_action_rate"),
        "same_state_shadow_votes_by_model": disagreements.get("by_model", {}),
        "policies": policy_summary,
        "interpretation": (
            "Prediction votes can differ while the shared decision guard and recovery action produce "
            "highly overlapping executed interventions. Compare model trigger sets with paired outcomes "
            "before attributing policy effects to prediction quality."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
