#!/usr/bin/env bash
# Launch experiments from scripts/vision/experiments/ one after another, each
# through scripts/vision/launch_experiment.sh (so each records its own
# run_info.txt), starting the next once the previous one has finished. The
# chain itself is detached from the terminal (nohup + setsid), so it survives
# a logout.
#
#   bash scripts/vision/launch_chain.sh imagenetr_lora_reuse imagenetr_tunable_ties imagenetr_baselines
#   tail -f logs/runs/vision/chain_<first>.log        # which experiment is running
#
# The chain stops, launching nothing more, if an experiment ends with a failed
# job: the later ones usually merge what the earlier ones trained, and a
# merge-only job would fail on the missing checkpoints anyway.

set -euo pipefail
cd "$(dirname "$0")/../.."

if [ -n "${LAUNCH_CHAIN_RUN:-}" ]; then
    for experiment in "$@"; do
        # shellcheck source=/dev/null
        log_dir=$(source "scripts/vision/experiments/${experiment}.sh"; echo "${log_dir}")
        echo "$(date '+%F %T') launch ${experiment} (${log_dir})"
        bash scripts/vision/launch_experiment.sh "${experiment}"
        sleep 5
        while kill -0 "$(cat "${log_dir}/runner.pid")" 2>/dev/null; do
            sleep 60
        done
        if cat "${log_dir}"/status* 2>/dev/null | grep -q '^FAILED'; then
            echo "$(date '+%F %T') ${experiment} has failed jobs; stopping the chain:"
            grep -h '^FAILED' "${log_dir}"/status* | sed 's/^/  /'
            exit 1
        fi
        echo "$(date '+%F %T') ${experiment} finished"
    done
    echo "$(date '+%F %T') chain finished"
    exit 0
fi

[ $# -ge 1 ] || { echo "usage: launch_chain.sh <experiment> [<experiment> ...]" >&2; exit 1; }
for experiment in "$@"; do
    [ -f "scripts/vision/experiments/${experiment}.sh" ] || { echo "no such experiment: ${experiment}" >&2; exit 1; }
done
mkdir -p logs/runs/vision
log=logs/runs/vision/chain_$1.log
LAUNCH_CHAIN_RUN=1 nohup setsid bash scripts/vision/launch_chain.sh "$@" >> "${log}" 2>&1 < /dev/null &
echo "chain started (pid $!); log: ${log}"
