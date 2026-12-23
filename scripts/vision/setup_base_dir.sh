#!/usr/bin/env bash
# Set up and check the QuickGELU base directory (MAGMAX_BASE_DIR) of one
# machine for the reruns in docs/additional_experiments_plan.md (§3.2, §3.3).
#
#   bash scripts/vision/setup_base_dir.sh zeus01
#
# The machine's settings are in scripts/vision/base_dirs/<machine>.sh. This
# script runs only on that machine (hostname check), so one machine's links
# can never be made on another. It:
#   1. creates the symlinks listed in `links` that are missing; one that
#      exists must already point where the settings say, or it stops. Nothing
#      is ever deleted or overwritten;
#   2. creates zeroshot_unpacked.pt from zeroshot.pt if the settings ask for
#      it (create_unpacked=1) and it is missing;
#   3. checks that zeroshot.pt and zeroshot_unpacked.pt are QuickGELU, the
#      free space, the memory and that the GPUs are free, and records the
#      result (with the sha256 of both zero-shot files) in
#      logs/runs/vision/base_dir_<machine>.txt.
# Exits 1 if any check fails.
#
# Short options only: test/characterization/test_cli_surface.py checks every
# long option a shell script uses.

set -euo pipefail
cd "$(dirname "$0")/../.."

machine=${1:?usage: setup_base_dir.sh <machine>, one of: $(ls scripts/vision/base_dirs | sed 's/\.sh$//' | tr '\n' ' ')}
settings=scripts/vision/base_dirs/${machine}.sh
[ -f "${settings}" ] || { echo "no such machine: ${settings}" >&2; exit 1; }
if [ "$(hostname)" != "${machine}" ]; then
    echo "this is $(hostname), not ${machine}: run it on ${machine}" >&2
    exit 1
fi
# shellcheck source=/dev/null
source "${settings}"

model_dir=${base_dir}/checkpoints/ViT-B-16
record=logs/runs/vision/base_dir_${machine}.txt
mkdir -p logs/runs/vision "${model_dir}"
failed=0

{
echo "===== $(date '+%F %T') ${settings} on $(hostname), commit $(git rev-parse HEAD | cut -c1-7) ====="
echo "base dir: ${base_dir}"

echo "links:"
for entry in "${links[@]}"; do
    name=${entry%%|*}
    target=${entry#*|}
    link=${model_dir}/${name}
    if [ ! -e "${target}" ]; then
        echo "  MISSING TARGET ${name} -> ${target}"
        failed=1
    elif [ -L "${link}" ]; then
        if [ "$(readlink -f "${link}")" = "$(readlink -f "${target}")" ]; then
            echo "  ok (exists) ${name} -> ${target}"
        else
            echo "  WRONG ${name} -> $(readlink "${link}") (settings: ${target}); not changed"
            failed=1
        fi
    elif [ -e "${link}" ]; then
        echo "  NOT A LINK ${link} (settings: link to ${target}); not changed"
        failed=1
    else
        mkdir -p "$(dirname "${link}")"
        ln -s "${target}" "${link}"
        echo "  created ${name} -> ${target}"
    fi
done

if [ "${create_unpacked:-0}" = "1" ] && [ ! -e "${model_dir}/zeroshot_unpacked.pt" ]; then
    echo "creating zeroshot_unpacked.pt from zeroshot.pt"
    MAGMAX_BASE_DIR=${base_dir} uv run python -c "import types; from src.backends.vision_backend import _ensure_unpacked_zeroshot_checkpoint as f; print(f(types.SimpleNamespace(model='ViT-B-16')))" 2>/dev/null || true
fi

echo "zero-shot checkpoints:"
for f in zeroshot.pt zeroshot_unpacked.pt; do
    p=${model_dir}/${f}
    if [ ! -e "${p}" ]; then
        echo "  MISSING ${f}"
        failed=1
        continue
    fi
    acts=$(uv run python -c "import sys, torch; from src.check_checkpoints import gelu_types; print(','.join(sorted(gelu_types(torch.load(sys.argv[1], map_location='cpu', weights_only=False)))))" "${p}" 2>/dev/null || true)
    sum=$(sha256sum "$(readlink -f "${p}")" | cut -d' ' -f1)
    if [ "${acts}" = "QuickGELU" ]; then
        echo "  ok ${f}: ${acts}, sha256 ${sum}"
    else
        echo "  NOT QUICKGELU ${f}: ${acts:-unreadable}, sha256 ${sum}"
        failed=1
    fi
done

free_gb=$(df -P -BG "${base_dir}" | awk 'NR == 2 { sub("G", "", $4); print $4 }')
if [ "${free_gb}" -ge "${min_free_gb}" ]; then
    echo "disk: ok, ${free_gb} GB free (need ${min_free_gb})"
else
    echo "disk: TOO LITTLE, ${free_gb} GB free (need ${min_free_gb})"
    failed=1
fi

mem_gb=$(free -g | awk '/^Mem:/ { print $2 }')
if [ "${mem_gb}" -ge "${min_mem_gb}" ]; then
    echo "memory: ok, ${mem_gb} GB (need ${min_mem_gb})"
else
    echo "memory: TOO LITTLE, ${mem_gb} GB (need ${min_mem_gb})"
    failed=1
fi

for gpu in ${free_gpus}; do
    n=$(nvidia-smi -i "${gpu}" -q -d PIDS | grep -c "Process ID" || true)
    if [ "${n}" = "0" ]; then
        echo "GPU ${gpu}: ok, free"
    else
        echo "GPU ${gpu}: BUSY, ${n} process(es)"
        failed=1
    fi
done

if [ "${failed}" = "0" ]; then echo "result: ready"; else echo "result: NOT ready"; fi
echo
} 2>&1 | tee -a "${record}"

grep -q "^result: ready" <(tail -n 2 "${record}")
