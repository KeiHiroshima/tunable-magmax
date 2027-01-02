#!/usr/bin/env bash
# Base directory for N2 of docs/rerun_nn2_plan.md (zeus03). NLP results are
# written beside the checkpoints, so the rerun gets a base directory of its
# own and the earlier results stay where they are:
#   - checkpoints, adapters and zeroshot.pt are symlinked;
#   - every method's results except Tunable MAGMAX's are copied, apart from
#     targets 11-15 (whose ratio changed to 1/3) - so N2 evaluates Tunable
#     MAGMAX on every target and the other methods on targets 11-15 only.
# Stops without changing anything if the destination already exists.
#
#   bash scripts/nlp/setup_rerun_base_dir.sh [destination]
set -euo pipefail

src=/mnt/ssd/KeiHiroshima/tunable_magmax
dst=${1:-/mnt/ssd/KeiHiroshima/tunable_magmax_nn2}
settings=(
    t5-base/sequential_finetuning/nlp_classification/LSB
    t5-base/sequential_finetuning/nlp_classification/LSB-lora-reuse
    t5-large/sequential_finetuning/nlp_classification/LSB-lora-reuse
)

if [ -e "${dst}" ]; then
    echo "${dst} already exists; remove it first to rebuild" >&2
    exit 1
fi

for model in t5-base t5-large; do
    mkdir -p "${dst}/checkpoints/${model}"
    ln -s "${src}/checkpoints/${model}/zeroshot.pt" "${dst}/checkpoints/${model}/zeroshot.pt"
done

for setting in "${settings[@]}"; do
    for run in "${src}/checkpoints/${setting}"/ft-pattern_*; do
        out="${dst}/checkpoints/${setting}/$(basename "${run}")"
        mkdir -p "${out}"
        for f in "${run}"/*; do
            name=$(basename "${f}")
            if [ -f "${f}" ]; then
                ln -s "${f}" "${out}/${name}"
            elif [ "${name}" != masked_magmax_with_targetdata ]; then
                mkdir "${out}/${name}"
                find "${f}" -maxdepth 1 -name '*.json' ! -name 'target1[1-5]_seed*.json' \
                    -exec cp -p {} "${out}/${name}/" \;
            fi
        done
    done
done

echo "built ${dst}:"
for setting in "${settings[@]}"; do
    echo "  ${setting}: $(find "${dst}/checkpoints/${setting}" -type l | wc -l) links," \
        "$(find "${dst}/checkpoints/${setting}" -name '*.json' | wc -l) result files"
done
