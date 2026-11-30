#!/usr/bin/env bash
# Entry point for the Gymnasium examples. Runs from the repo root with the
# backend venv; the extra packages (SB3, sb3-contrib, video, box2d, matplotlib)
# are pulled in per run via `uv run --with` and are not project deps.
#
#   run.sh train <algo> <env> <seed> [args...]   one run (args go to the algo CLI)
#   run.sh all [parallel]                        every algo x env x seed 0-2 (default 6 at a time)
#   run.sh report [env]                          runs/<env>/report.html (all envs if omitted)
#   run.sh plot <env>                            runs/<env>/curves.png
#   run.sh random <env> [args...]                random-policy baseline
#
#   algos: ppo a2c trpo dqn qrdqn     envs: cartpole acrobot mountaincar lunarlander
set -euo pipefail

ALGOS=(ppo a2c trpo dqn qrdqn)
ENVS=(cartpole acrobot mountaincar lunarlander)
SEEDS=(0 1 2)
PKG=example.gymnasium
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
LOG_DIR="$HERE/runs/logs"
TRAIN_WITH=(
  --with stable-baselines3 --with sb3-contrib
  --with moviepy --with "gymnasium[classic-control,box2d]"
)

usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }

check() {  # check <value> <allowed...>
  local v=$1; shift
  for a in "$@"; do [[ $v == "$a" ]] && return 0; done
  echo "unknown value: $v (expected one of: $*)" >&2
  exit 1
}

uvrun() { (cd "$ROOT" && uv run --project backend "$@"); }

cmd=${1:-}
[[ $# -gt 0 ]] && shift
case $cmd in
  train)
    [[ $# -ge 3 ]] || usage
    check "$1" "${ALGOS[@]}"; check "$2" "${ENVS[@]}"
    algo=$1 env=$2 seed=$3; shift 3
    uvrun "${TRAIN_WITH[@]}" python -m "$PKG.algos.$algo" --env "$env" --seed "$seed" "$@"
    ;;
  _job)  # internal: one `all` job with its own log file and a one-line summary
    algo=$1 env=$2 seed=$3
    log="$LOG_DIR/${env}_${algo}_seed${seed}.log"
    rc=0
    "${BASH_SOURCE[0]}" train "$algo" "$env" "$seed" >"$log" 2>&1 || rc=$?
    last=$(grep '^step=' "$log" | tail -1 | grep -o 'step=[^ ]*\|eval_mean=[^ ]*' | tr '\n' ' ' || true)
    echo "$(date +%H:%M:%S) rc=$rc $env $algo seed$seed $last"
    ;;
  all)
    parallel=${1:-6}
    mkdir -p "$LOG_DIR"
    for env in "${ENVS[@]}"; do for algo in "${ALGOS[@]}"; do for seed in "${SEEDS[@]}"; do
      printf '%s %s %s\n' "$algo" "$env" "$seed"
    done; done; done | xargs -P "$parallel" -L 1 "${BASH_SOURCE[0]}" _job
    ;;
  report)
    if [[ $# -ge 1 ]]; then
      check "$1" "${ENVS[@]}"
      uvrun python -m "$PKG.tools.report" --env "$1"
    else
      uvrun python -m "$PKG.tools.report"
    fi
    ;;
  plot)
    [[ $# -ge 1 ]] || usage
    check "$1" "${ENVS[@]}"
    uvrun --with matplotlib python -m "$PKG.tools.plot" --env "$1"
    ;;
  random)
    [[ $# -ge 1 ]] || usage
    check "$1" "${ENVS[@]}"
    env=$1; shift
    uvrun --with "gymnasium[box2d]" python -m "$PKG.tools.random_policy" --env "$env" "$@"
    ;;
  *) usage ;;
esac
