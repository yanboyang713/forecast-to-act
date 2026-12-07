"""Train recovery-benefit regressors and select policies by matched first-action replay.

Only baseline-trajectory prefixes are used as inputs. At most one V1 recovery
can be executed, permanently replacing the original controller. Consequently,
a first-trigger policy on the measured grid can be replayed using its matched
forced outcome, without assuming anything about post-intervention states.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TIMES = (7, 10, 13, 16, 19, 22, 25, 28)
MODES = ("time", "current", "temporal")
THRESHOLDS = (-1., -.5, 0., .25, .5, 1., 1.5, 2., 3., 4., 5., 6., 8., 10.)
FAIL_COST, ACTION_COST, STEP_COST = 10., .5, .01


def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_dataset(root):
    root = Path(root)
    cfg = json.loads((root/"configuration.json").read_text())
    if tuple(cfg["times"]) != TIMES or cfg["recovery"] != "goal_aware" or cfg["env_lifecycle"] != "fresh_per_rollout":
        raise ValueError(f"Incompatible dataset configuration: {root}")
    baselines = read_jsonl(root/"baseline_results.jsonl")
    baseline = {b["seed"]: b for b in baselines}
    expected = set(range(cfg["seed_base"], cfg["seed_base"] + cfg["episodes"]))
    if set(baseline) != expected or len(baselines) != len(expected):
        raise ValueError(f"Incomplete or duplicate baselines: {root}")
    groups = defaultdict(dict)
    for p in read_jsonl(root/"timing_pairs.jsonl"):
        s, t = p["seed"], p["forced_step"]
        if s not in baseline or t not in TIMES or t in groups[s]:
            raise ValueError(f"Unexpected or duplicate pair {s}/{t}")
        b = baseline[s]
        if not p["prefix_matches"] or p["baseline_success"] != b["success"] or p["baseline_steps"] != b["steps"] or not np.isclose(p["baseline_cost"], b["cost"]):
            raise ValueError(f"Unmatched or inconsistent pair {s}/{t}")
        eligible = t < b["steps"]
        if bool(p["eligible"]) != eligible:
            raise ValueError(f"Eligibility mismatch {s}/{t}")
        if eligible:
            if p["interventions"] != 1 or not np.isclose(p["cost_benefit"], b["cost"]-p["forced_cost"]):
                raise ValueError(f"Invalid treatment/target {s}/{t}")
            for key, dim in (("current_features", 7), ("temporal_features", 21)):
                x = np.asarray(p[key], float)
                if x.shape != (dim,) or not np.all(np.isfinite(x)):
                    raise ValueError(f"Invalid {key} {s}/{t}")
            if p["stage"] not in (0,1):
                raise ValueError(f"Invalid stage {s}/{t}")
        elif p["interventions"] != 0 or p["forced_success"] != b["success"] or p["forced_steps"] != b["steps"]:
            raise ValueError(f"Invalid unreachable pair {s}/{t}")
        groups[s][t] = p
    if any(set(groups[s]) != set(TIMES) for s in baseline):
        raise ValueError(f"Missing timing pairs: {root}")
    return baseline, groups


def feature(mode, t, stage, current=None, temporal=None):
    # Saturated time-only baseline: each decision time has its own indicator.
    time = [float(t == k) for k in TIMES]
    if mode == "time":
        return np.asarray(time, float)
    if mode not in ("current", "temporal"):
        raise ValueError(mode)
    values = current if mode == "current" else temporal
    return np.asarray(time + [float(stage)] + list(values), float)


def pair_feature(mode, p):
    return feature(mode, p["forced_step"], p["stage"], p["current_features"], p["temporal_features"])


def training_arrays(data, mode):
    _, groups = data
    rows = [p for s in sorted(groups) for t,p in sorted(groups[s].items()) if p["eligible"]]
    return np.stack([pair_feature(mode,p) for p in rows]), np.array([p["cost_benefit"] for p in rows])


def score_groups(data, mode, model):
    _, groups = data
    rows = [p for s in sorted(groups) for t,p in sorted(groups[s].items()) if p["eligible"]]
    pred = model.predict(np.stack([pair_feature(mode,p) for p in rows]))
    return {(p["seed"],p["forced_step"]): float(v) for p,v in zip(rows,pred)}


def replay(data, scores=None, threshold=None, fixed_step=None):
    baseline, groups = data
    rows = []
    for s,b in sorted(baseline.items()):
        t_selected = None
        for t,p in sorted(groups[s].items()):
            if not p["eligible"]:
                continue
            if fixed_step == t or (scores is not None and threshold is not None and scores[s,t] >= threshold):
                t_selected = t
                break
        if t_selected is None:
            success, steps, cost = b["success"], b["steps"], b["cost"]
        else:
            p = groups[s][t_selected]
            success, steps, cost = p["forced_success"], p["forced_steps"], p["forced_cost"]
        rows.append(dict(seed=s, success=success, steps=steps, cost=cost,
                         trigger_step=t_selected, interventions=int(t_selected is not None),
                         baseline_success=b["success"], baseline_cost=b["cost"]))
    return rows


def summarize(rows):
    n = len(rows)
    return dict(episodes=n, successes=sum(r["success"] for r in rows),
                success_rate=sum(r["success"] for r in rows)/n,
                interventions=sum(r["interventions"] for r in rows),
                rescued=sum(not r["baseline_success"] and r["success"] for r in rows),
                harmed=sum(r["baseline_success"] and not r["success"] for r in rows),
                mean_steps=float(np.mean([r["steps"] for r in rows])),
                mean_cost=float(np.mean([r["cost"] for r in rows])),
                trigger_counts=dict(sorted(Counter(str(r["trigger_step"]) for r in rows if r["trigger_step"] is not None).items())))


def rank(metrics):
    return metrics["mean_cost"], -metrics["success_rate"], metrics["interventions"]


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def fit(train_root, val_root, out):
    train, val = load_dataset(train_root), load_dataset(val_root)
    if set(train[0]) & set(val[0]):
        raise ValueError("Train/validation episode seeds overlap")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base = summarize(replay(val))
    fixed = {str(t): summarize(replay(val,fixed_step=t)) for t in TIMES}
    best_fixed = min([None,*TIMES], key=lambda t: rank(base if t is None else fixed[str(t)]))
    selection = dict(times=list(TIMES), train_seeds=sorted(train[0]), validation_seeds=sorted(val[0]),
                     fixed_step=best_fixed, selected={}, objective="minimize validation mean illustrative cost",
                     target="continue cost minus immediate V1 recovery cost; not value of waiting then recovering")
    results = {"no_intervention":base, "fixed_time":fixed, "models":{}}
    for mode in MODES:
        x,y = training_arrays(train,mode)
        # Same model families and hyperparameters for current vs temporal.
        # Time-only uses a saturated regularized per-time mean via ridge.
        candidates = {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.))}
        if mode != "time":
            candidates["hist_gbr"] = HistGradientBoostingRegressor(
                max_iter=100, max_leaf_nodes=7, min_samples_leaf=30,
                learning_rate=.06, l2_regularization=5., early_stopping=False,
                random_state=42)
        best_rank = rank(base)
        chosen = {"family":None, "threshold":None, "metrics":base}
        all_metrics = {}
        for family, model in candidates.items():
            model.fit(x,y)
            joblib.dump(model,out/f"{mode}_{family}.joblib")
            scores = score_groups(val,mode,model)
            _, groups = val
            err = [v-groups[s][t]["cost_benefit"] for (s,t),v in scores.items()]
            table = {}
            for tau in THRESHOLDS:
                m = summarize(replay(val,scores,tau))
                table[str(tau)] = m
                if rank(m) < best_rank:
                    best_rank = rank(m)
                    chosen = {"family":family, "threshold":tau, "metrics":m}
            all_metrics[family] = {"validation_pair_mae":float(np.mean(np.abs(err))),
                                   "validation_pair_rmse":float(np.sqrt(np.mean(np.square(err)))),
                                   "thresholds":table}
        selection["selected"][mode] = chosen
        results["models"][mode] = all_metrics
    write_json(out/"selection.json",selection)
    write_json(out/"validation_metrics.json",results)
    print(json.dumps({"no_intervention":base,"fixed_step":best_fixed,
                      "fixed_metrics":base if best_fixed is None else fixed[str(best_fixed)],
                      "selected":selection["selected"]},indent=2))


def locked_replay(dataset, model_dir, out):
    data = load_dataset(dataset)
    model_dir, out = Path(model_dir), Path(out)
    config = json.loads((model_dir/"selection.json").read_text())
    if set(data[0]) & (set(config["train_seeds"]) | set(config["validation_seeds"])):
        raise ValueError("Test seeds overlap training or validation")
    policies = {"no_intervention":replay(data),
                "fixed_time":replay(data,fixed_step=config["fixed_step"])}
    for mode,c in config["selected"].items():
        scores = None if c["family"] is None else score_groups(data,mode,joblib.load(model_dir/f"{mode}_{c['family']}.joblib"))
        policies[mode] = replay(data,scores,c["threshold"])
    out.mkdir(parents=True,exist_ok=True)
    metrics = {p:summarize(rows) for p,rows in policies.items()}
    write_json(out/"test_replay_metrics.json",metrics)
    with (out/"test_replay_episodes.jsonl").open("w") as f:
        for p,rows in policies.items():
            for r in rows:
                f.write(json.dumps(dict(policy=p,**r))+"\n")
    print(json.dumps(metrics,indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--train",required=True)
    tr.add_argument("--validation",required=True)
    tr.add_argument("--out",required=True)
    te = sub.add_parser("replay-test")
    te.add_argument("--dataset",required=True)
    te.add_argument("--models",required=True)
    te.add_argument("--out",required=True)
    a = p.parse_args()
    if a.command=="train":
        fit(a.train,a.validation,a.out)
    else:
        locked_replay(a.dataset,a.models,a.out)


if __name__ == "__main__":
    main()
