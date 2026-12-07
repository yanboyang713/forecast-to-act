"""Matched-seed forced V1 recovery timing study (development data)."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import forecast_extensions as ext
import experiment as core

DEFAULT_TIMES = [7, 10, 13, 16, 19, 22, 25, 28]
POSE_KEYS = ("true_cube_xyz_m", "true_tcp_xyz_m", "goal_xyz_m",
             "estimated_cube_xyz_m", "estimated_tcp_xyz_m")


def compare_prefix(base, forced, step, atol=1e-6):
    """Check recorded poses and commands, not hidden simulator state."""
    b, f = base["trajectory"], forced["trajectory"]
    n = min(step, len(b), len(f))
    for i in range(n):
        for key in (*POSE_KEYS, "control_command"):
            if not np.allclose(b[i][key], f[i][key], atol=atol, rtol=0):
                return False, f"prefix_{key}_at_{i}"
        if b[i]["controller_stage_before"] != f[i]["controller_stage_before"]:
            return False, f"prefix_stage_at_{i}"
    if len(b) <= step:
        if len(f) != len(b) or forced["success"] != base["success"] or forced["interventions"] != 0:
            return False, "terminated_episode_mismatch"
        return True, "not_reached"
    if len(f) <= step:
        return False, "forced_ended_early"
    for key in POSE_KEYS:
        if not np.allclose(b[step][key], f[step][key], atol=atol, rtol=0):
            return False, f"trigger_{key}"
    if b[step]["controller_stage_before"] != f[step]["controller_stage_before"]:
        return False, "trigger_stage"
    if forced["interventions"] != 1 or not f[step]["action_trigger"]:
        return False, "missing_forced_action"
    return True, "matched"


def run_one(seed, forced_step=None, models=None):
    env = core.env_factory()
    try:
        return ext.one_rollout(env, seed, models or {}, mode=None,
                               intervention="goal_aware", decision_rule="risk_only",
                               forced_step=forced_step, trace=True)
    finally:
        env.close()


def make_pair(base, forced, step):
    matched, status = compare_prefix(base, forced, step)
    eligible = matched and status == "matched"
    out = {
        "seed": base["seed"], "noise_mm": base["noise_mm"], "forced_step": step,
        "prefix_matches": matched, "status": status, "eligible": eligible,
        "baseline_success": base["success"], "forced_success": forced["success"],
        "baseline_steps": base["steps"], "forced_steps": forced["steps"],
        "baseline_cost": base["cost"], "forced_cost": forced["cost"],
        "interventions": forced["interventions"],
        "cost_benefit": base["cost"] - forced["cost"] if eligible else None,
        "rescued": bool(eligible and not base["success"] and forced["success"]),
        "harmed": bool(eligible and base["success"] and not forced["success"]),
    }
    if eligible:
        history = base["trajectory"][step-core.WINDOW+1:step+1]
        obs = [core.features(np.array(r["estimated_cube_xyz_m"]),
                             np.array(r["goal_xyz_m"]),
                             np.array(r["estimated_tcp_xyz_m"])) for r in history]
        out["history"] = np.asarray(obs).tolist()
        out["current_features"] = core.input_for_model(obs, "current").tolist()
        out["temporal_features"] = core.input_for_model(obs, "temporal").tolist()
        out["stage"] = base["trajectory"][step]["controller_stage_before"]
        out["remaining_steps"] = core.MAX_STEPS - step
        out["shadow_raw_risks"] = next((r["shadow_raw_risks"] for r in base["decisions"]
                                        if r["t"] == step), {})
    return out


def summarize(baselines, pairs, times):
    by_seed = defaultdict(list)
    for p in pairs:
        by_seed[p["seed"]].append(p)
    valid = [p for p in pairs if p["eligible"]]
    complete = [b for b in baselines if len(by_seed[b["seed"]]) == len(times)
                and all(p["prefix_matches"] for p in by_seed[b["seed"]])]
    recoverable = [b["seed"] for b in complete if not b["success"]
                   and any(p["rescued"] for p in by_seed[b["seed"]])]
    harmed = [b["seed"] for b in complete if b["success"]
              and any(p["harmed"] for p in by_seed[b["seed"]])]
    by_time = {}
    for t in times:
        rows = [p for p in pairs if p["forced_step"] == t]
        good = [p for p in rows if p["eligible"]]
        by_time[str(t)] = {
            "eligible": len(good), "not_reached": sum(p["status"] == "not_reached" for p in rows),
            "prefix_mismatches": sum(not p["prefix_matches"] for p in rows),
            "baseline_failures_eligible": sum(not p["baseline_success"] for p in good),
            "baseline_successes_eligible": sum(p["baseline_success"] for p in good),
            "rescues": sum(p["rescued"] for p in good), "harms": sum(p["harmed"] for p in good),
            "mean_cost_benefit_eligible": float(np.mean([p["cost_benefit"] for p in good])) if good else None,
        }
    return {
        "episodes": len(baselines), "baseline_successes": sum(b["success"] for b in baselines),
        "baseline_failures": sum(not b["success"] for b in baselines),
        "eligible_pairs": len(valid), "prefix_mismatches": sum(not p["prefix_matches"] for p in pairs),
        "complete_matched_seeds": len(complete),
        "complete_matched_baseline_failures": sum(not b["success"] for b in complete),
        "recoverable_failure_seeds": recoverable, "harm_possible_success_seeds": harmed,
        "retrospective_oracle_successes_complete_seeds": sum(b["success"] for b in complete) + len(recoverable),
        "by_time": by_time,
        "note": "Oracle chooses continue or best tested time with hindsight; not a deployable policy or universal upper bound. Pose/command agreement does not certify hidden physics state."
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--seed-base", type=int, required=True)
    p.add_argument("--times", type=int, nargs="+", default=DEFAULT_TIMES)
    p.add_argument("--models", help="Optional existing models for shadow scores only")
    p.add_argument("--skip-unreached", action="store_true",
                   help="Infer no-op outcomes for times after baseline termination; rerun earliest unreachable time as a per-seed control")
    args = p.parse_args()
    times = sorted(set(args.times))
    if args.episodes < 1 or any(not core.WINDOW-1 <= t <= min(ext.SCORING_END, core.MAX_STEPS-1) for t in times):
        p.error("Positive episode count and intervention times within scored window required")
    models = ext.load_models(args.models, ["current", "temporal"]) if args.models else {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    baselines, pairs = [], []
    ext.dump_json(out/"configuration.json", {"seed_base": args.seed_base, "episodes": args.episodes,
        "times": times, "recovery": "goal_aware", "env_lifecycle": "fresh_per_rollout",
        "models": args.models, "prefix_atol": 1e-6, "skip_unreached": args.skip_unreached, "status": "started"})
    with (out/"baseline_results.jsonl").open("w") as bf, (out/"timing_pairs.jsonl").open("w") as pf:
        for seed in range(args.seed_base, args.seed_base+args.episodes):
            b = run_one(seed, models=models)
            brief = {k:v for k,v in b.items() if k not in ("trajectory", "decisions")}
            baselines.append(brief)
            bf.write(json.dumps(brief, allow_nan=False)+"\n")
            bf.flush()
            verified_unreached = False
            for t in times:
                inferred = args.skip_unreached and t >= b["steps"] and verified_unreached
                f = b if inferred else run_one(seed, t, models=models)
                row = make_pair(b, f, t)
                row["inferred_unreached"] = bool(inferred)
                if t >= b["steps"] and row["status"] == "not_reached" and not inferred:
                    verified_unreached = True
                pairs.append(row)
                pf.write(json.dumps(row, allow_nan=False)+"\n")
                pf.flush()
            print(f"seed={seed} baseline={b['success']} rescues={sum(p['rescued'] for p in pairs[-len(times):])}", flush=True)
    summary = summarize(baselines, pairs, times)
    ext.dump_json(out/"timing_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
