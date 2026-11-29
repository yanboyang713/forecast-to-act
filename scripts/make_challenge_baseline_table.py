#!/usr/bin/env python3
"""Render the fixed-noise no-predictor result table from measured JSON."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    metrics = json.loads(args.metrics.read_text())["no_intervention"]
    config = json.loads(args.configuration.read_text())
    successes = int(metrics["successes"])
    episodes = int(metrics["episodes"])
    failures = episodes - successes
    noise_mm = config["fixed_observation_noise_mm"]
    seed_base = int(config["seed_base"])
    last_seed = seed_base + episodes - 1

    output = rf"""\begin{{table}}[t]
\centering
\caption{{Separate no-predictor challenge baseline under fixed observation noise. This cohort is not directly comparable to the mixed-noise predictor policy tests.}}
\label{{tab:challenge-baseline}}
\footnotesize
\begin{{tabular}}{{lrrrr}}
\toprule
Policy & Noise (mm) & Success & Failure & Mean steps \\
\midrule
No predictor, no intervention & {noise_mm:g} & {successes}/{episodes} & {failures}/{episodes} & {metrics['mean_steps']:.2f} \\
\bottomrule
\end{{tabular}}
\par\smallskip
\begin{{minipage}}{{0.95\linewidth}}\footnotesize
Fresh ManiSkill/SAPIEN CPU-physics episodes; seeds {seed_base}--{last_seed}.\
\end{{minipage}}
\end{{table}}
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output)


if __name__ == "__main__":
    main()
