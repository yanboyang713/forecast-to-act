"""Resume the forced-timing study using short-lived, isolated Python workers.

A native crash cannot kill the supervising process. Complete seed records are
checkpointed; incomplete seeds are retried, never silently omitted. This does
not change the simulator backend or the recovery/controller policies.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def read_jsonl(path):
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            print(f"Warning: ignoring incomplete final record in {path}", flush=True)
    return rows


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--seed-base", type=int, required=True)
    p.add_argument("--times", type=int, nargs="+", default=[7,10,13,16,19,22,25,28])
    p.add_argument("--models")
    p.add_argument("--skip-unreached", action="store_true")
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--single-retries", type=int, default=2,
                   help="Number of attempts for a repeatedly crashing single seed")
    p.add_argument("--reuse", help="Optional original forced_timing.py output (including partial runs)")
    a = p.parse_args()
    times = sorted(set(a.times))
    if min(a.episodes, a.batch_size, a.single_retries) < 1 or any(t < 5 or t > 29 for t in times):
        p.error("Positive counts and decision times in [5,29] required")
    seeds = list(range(a.seed_base, a.seed_base + a.episodes))
    allowed = set(seeds)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = out / "completed"
    attempts = out / "attempts"
    checkpoints.mkdir(exist_ok=True)
    attempts.mkdir(exist_ok=True)
    models = str(Path(a.models).resolve()) if a.models else None
    manifest = dict(seed_base=a.seed_base, episodes=a.episodes, times=times,
                    models=models, recovery="goal_aware", env_lifecycle="fresh_per_rollout",
                    prefix_atol=1e-6, skip_unreached=a.skip_unreached)
    config = out / "configuration.json"
    if config.exists() and json.loads(config.read_text()) != manifest:
        raise SystemExit("Output directory has a different configuration; use a new --out.")
    atomic_json(config, manifest)

    def ingest(source):
        source = Path(source)
        cfg = json.loads((source/"configuration.json").read_text()) if (source/"configuration.json").exists() else None
        if cfg is None:
            return 0
        if bool(cfg.get("skip_unreached", False)) != a.skip_unreached:
            raise ValueError(f"Different skip-unreached setting in {source}")
        for key in ("times", "recovery", "env_lifecycle", "prefix_atol"):
            if cfg.get(key) != manifest[key]:
                raise ValueError(f"Incompatible {key} in {source}")
        src_models = str(Path(cfg["models"]).resolve()) if cfg.get("models") else None
        if src_models != models:
            raise ValueError(f"Different model path in {source}")
        baseline = read_jsonl(source/"baseline_results.jsonl")
        pairs = read_jsonl(source/"timing_pairs.jsonl")
        by_seed = {}
        for row in pairs:
            by_seed.setdefault(row["seed"], []).append(row)
        seen = set()
        added = 0
        for b in baseline:
            seed = b["seed"]
            if seed in seen:
                raise ValueError(f"Duplicate baseline {seed} in {source}")
            seen.add(seed)
            if seed not in allowed:
                continue
            rows = by_seed.get(seed, [])
            if len(rows) != len(times) or sorted(r["forced_step"] for r in rows) != times:
                continue
            if any(r["baseline_success"] != b["success"] or r["baseline_steps"] != b["steps"]
                   or abs(r["baseline_cost"] - b["cost"]) > 1e-9
                   or r["noise_mm"] != b["noise_mm"] for r in rows):
                raise ValueError(f"Inconsistent baseline records for seed {seed} in {source}")
            dest = checkpoints/f"{seed}.json"
            if not dest.exists():
                atomic_json(dest, {"baseline": b, "pairs": sorted(rows, key=lambda r: r["forced_step"]),
                                   "source": str(source)})
                added += 1
        return added

    if a.reuse:
        if Path(a.reuse).resolve() == out:
            p.error("--reuse must be a separate original output directory")
        print(f"Recovered {ingest(a.reuse)} complete seeds from previous run.", flush=True)
    # Recover records written before an interrupted supervisor shut down.
    for folder in sorted(attempts.iterdir()):
        if folder.is_dir():
            ingest(folder)
    worker = Path(__file__).resolve().with_name("forced_timing.py")
    batch_size = a.batch_size
    single_failures = {}
    while True:
        missing = [s for s in seeds if not (checkpoints/f"{s}.json").exists()]
        if not missing:
            break
        first = missing[0]
        missing_set = set(missing)
        batch = [first]
        while len(batch) < batch_size and batch[-1]+1 in missing_set:
            batch.append(batch[-1]+1)
        folder = Path(tempfile.mkdtemp(prefix=f"{first}_", dir=attempts))
        command = [sys.executable, "-X", "faulthandler", "-u", str(worker),
                   "--out", str(folder), "--seed-base", str(first), "--episodes", str(len(batch)),
                   "--times", *map(str, times)]
        if models:
            command += ["--models", models]
        if a.skip_unreached:
            command.append("--skip-unreached")
        print(f"Completed {len(seeds)-len(missing)}/{len(seeds)}; running seeds {first}..{batch[-1]}", flush=True)
        logfile = folder/"worker.log"
        with logfile.open("w") as log:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        added = ingest(folder)
        pending = [s for s in batch if not (checkpoints/f"{s}.json").exists()]
        print(f"Worker exit={proc.returncode}; saved {added} complete seeds; log={logfile}", flush=True)
        if proc.returncode or pending:
            print("\n".join(logfile.read_text(errors="replace").splitlines()[-20:]), flush=True)
            if not pending:
                continue
            if len(batch) == 1:
                single_failures[first] = single_failures.get(first, 0)+1
                if single_failures[first] >= a.single_retries:
                    raise SystemExit(f"Seed {first} repeatedly failed. Stopping without skipping it. "
                                     f"Progress is saved; inspect {logfile} and rerun the same command.")
            batch_size = 1
            print("Falling back to one seed per fresh Python process.", flush=True)

    baseline, pairs = [], []
    for seed in seeds:
        obj = json.loads((checkpoints/f"{seed}.json").read_text())
        b, rows = obj["baseline"], obj["pairs"]
        if b["seed"] != seed or any(r["seed"] != seed for r in rows) or sorted(r["forced_step"] for r in rows) != times:
            raise ValueError(f"Invalid checkpoint for {seed}")
        baseline.append(b)
        pairs.extend(rows)
    # Import analysis only after all worker processes have exited.
    from forced_timing import summarize
    for name, rows in (("baseline_results.jsonl", baseline), ("timing_pairs.jsonl", pairs)):
        dest = out/name
        tmp = dest.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in rows))
        tmp.replace(dest)
    summary = summarize(baseline, pairs, times)
    atomic_json(out/"timing_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
