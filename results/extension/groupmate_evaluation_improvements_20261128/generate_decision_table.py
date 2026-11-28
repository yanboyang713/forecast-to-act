"""Generate the report table from the measured held-out decision JSON."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
metrics = json.loads((ROOT / "test_candidate_tau065/decision_metrics.json").read_text())
paired = json.loads((ROOT / "test_candidate_tau065/paired_results.json").read_text())


def row(key, label):
    m = metrics[key]
    if key == "no_intervention":
        rescued_harmed, delta_ci = "--", "--"
    else:
        p = paired[key]
        rescued_harmed = f"{p['rescued']}/{p['harmed']}"
        lo, hi = p["paired_95_ci_cost_difference"]
        delta_ci = f"[{lo:.3f}, {hi:.3f}]"
    n_interventions = round(m["mean_interventions"] * m["episodes"])
    return (
        f"{label} & {m['successes']}/{m['episodes']} & "
        f"{m['mean_interventions']:.2f} ({n_interventions}) & "
        f"{m['mean_steps']:.2f} & {m['illustrative_cost']:.3f} & "
        f"{rescued_harmed} & {delta_ci} \\\\"
    )


table = r"""\begin{table}[t]
\centering
\footnotesize
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrl}
\toprule
Policy & Successes & Interventions/ep. (total) & Steps & Cost & Rescued/harmed & $\Delta$cost 95\% CI \\
\midrule
""" + "\n".join(
    [
        row("no_intervention", "No intervention"),
        row("current_tau_0.65", "Current state, $\\tau=0.65$"),
        row("temporal_tau_0.65", "Temporal, $\\tau=0.65$"),
    ]
) + r"""
\bottomrule
\end{tabular}
}
\caption{Secondary re-approach candidates on test seeds 950000--950099. Threshold 0.65 was the lowest-cost intervention candidate on validation seeds 940000--940029, but validation selected no intervention overall. Cost weights are 10 per failure, 0.5 per intervention, and 0.01 per step. The final column gives a paired episode-bootstrap 95\% interval for cost difference versus no intervention.}
\label{tab:reapproach-candidates}
\end{table}
"""
(ROOT / "decision_table.tex").write_text(table)
