#!/usr/bin/env bash
# Backward-compatible entry point; new work should use run_experiment.sh.
set -euo pipefail
echo 'run_real_experiment.sh is now a compatibility alias for the unified workflow.' >&2
exec "$(dirname "$0")/run_experiment.sh" all "$@"
