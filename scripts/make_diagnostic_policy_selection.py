#!/usr/bin/env python3
"""Lock diagnostic F1 thresholds as candidate closed-loop policy thresholds."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    diagnostics = json.loads(args.diagnostics.read_text())
    modes = list(diagnostics["models"])
    selected = {}
    for mode, result in diagnostics["models"].items():
        threshold = float(result["threshold_selected_on_validation"])
        selected[mode] = {
            "policy": f"{mode}_tau_{threshold:g}",
            "threshold": threshold,
            "threshold_objective": "validation episode-level F1 for eventual episode failure",
        }

    selection = {
        "selected": selected,
        "models": modes,
        "env_lifecycle": "fresh_per_rollout",
        "intervention": "reapproach",
        "variant": "raw",
        "decision_rule": "stage_stall_guard",
        "near_goal_m": 0.08,
        "min_progress_m": 0.003,
        "stall_epsilon_m": 0.005,
        "min_push_steps": 3,
        "stall_confirmations": 3,
        "retry_improvement_m": 0.015,
        "fixed_observation_noise_mm": 25.0,
        "threshold_source": str(args.diagnostics),
        "selection": (
            "Diagnostic cutoffs selected on validation-only episode-level F1; "
            "tested as locked active-policy thresholds on fresh matched seeds."
        ),
        "note": "Policy threshold is evaluated prospectively; do not tune using test outcomes.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
