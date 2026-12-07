#!/usr/bin/env python3
"""Combine measured closed-loop policy cohorts without pooling comparisons."""

import argparse
import json
from pathlib import Path


def read_json(path: str):
    return json.loads(Path(path).read_text())


def add_policy_rows(rows, decisions, paired, selection, seed_base, condition, labels):
    episodes = int(decisions["no_intervention"]["episodes"])
    seed_range = f"{seed_base}--{seed_base + episodes - 1}"
    for model, chosen in selection["selected"].items():
        policy = chosen["policy"]
        result = decisions[policy]
        delta = paired[policy]
        ci = delta["paired_95_ci_success_rate_difference"]
        change = (f"{delta['mean_success_rate_difference_vs_none']:+.3f} "
                  f"[{ci[0]:+.3f}, {ci[1]:+.3f}]")
        threshold = "--" if chosen["threshold"] is None else f"{chosen['threshold']:.2g}"
        label = labels.get(model, model)
        rows.append(
            f"{label} & {condition}, {seed_range} & {threshold} "
            f"& {result['successes']}/{result['episodes']} "
            f"& {result['episodes'] - result['successes']} & {change} "
            f"& {result['mean_interventions']:.2f} & {result['mean_steps']:.2f} "
            f"& {result['illustrative_cost']:.3f} " + chr(92) * 2
        )
    baseline = decisions["no_intervention"]
    rows.append(
        f"No intervention & {condition}, {seed_range} & -- "
        f"& {baseline['successes']}/{baseline['episodes']} "
        f"& {baseline['episodes'] - baseline['successes']} & -- & 0.00 "
        f"& {baseline['mean_steps']:.2f} & {baseline['illustrative_cost']:.3f} "
        + chr(92) * 2
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models-decisions", "models-paired", "models-selection",
                 "arma-decisions", "arma-paired", "arma-selection",
                 "challenge-decisions", "challenge-configuration", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--models-seed-base", type=int, default=992000)
    parser.add_argument("--arma-seed-base", type=int, default=994000)
    args = parser.parse_args()

    labels = {
        "current": "MLP current", "temporal": "MLP temporal",
        "temporal_rich": "MLP rich temporal", "temporal_large": "MLP large temporal",
        "logistic_current": "Logistic current", "logistic_temporal": "Logistic temporal",
        "random_forest_temporal": "Random Forest temporal",
        "random_forest_rich": "Random Forest rich temporal",
        "arma": "ARMA + logistic",
    }
    rows = []
    add_policy_rows(rows, read_json(args.models_decisions), read_json(args.models_paired),
                    read_json(args.models_selection), args.models_seed_base,
                    "Mixed noise (0/5/12/25 mm)", labels)
    add_policy_rows(rows, read_json(args.arma_decisions), read_json(args.arma_paired),
                    read_json(args.arma_selection), args.arma_seed_base,
                    "Mixed noise (0/5/12/25 mm)", labels)

    challenge = read_json(args.challenge_decisions)["no_intervention"]
    config = read_json(args.challenge_configuration)
    count = int(challenge["episodes"])
    first = int(config["seed_base"])
    last = first + count - 1
    sigma = float(config["fixed_observation_noise_mm"])
    rows.append(
        f"No predictor, no intervention & Fixed {sigma:g} mm, {first}--{last} & -- "
        f"& {challenge['successes']}/{count} & {count - challenge['successes']} & -- & 0.00 "
        f"& {challenge['mean_steps']:.2f} & {challenge['illustrative_cost']:.3f} "
        + chr(92) * 2
    )

    text = [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize",
        r"\caption{Closed-loop ManiSkill policy outcomes. The eight-model and ARMA rows use separate mixed-noise cohorts and their own matched no-intervention baselines; the fixed-25-mm row is a separate no-predictor challenge baseline. Paired success changes are computed only within each matched cohort. Cost weights are illustrative.}",
        r"\label{tab:closed-loop-policies}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrlrrr}", r"\toprule",
        r"Model / policy & Condition / seeds & Selected $\tau$ & Success & Failures & $\Delta$ success [95\% CI] & Interventions/ep. & Mean steps & Mean cost \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}}", r"\end{table*}",
    ]
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
