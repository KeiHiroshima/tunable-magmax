#!/usr/bin/env bash
# Fine-tune and merge one dataset (CIFAR100 or ImageNetR) for every (variant,
# n_splits, seed), three jobs at a time, one per GPU. The experiments run with it, and their fixed
# settings, are in scripts/vision/experiments/; launch one with
# scripts/vision/launch_experiment.sh.
#
#   variant    what is trained                             results (dir_name)
#   full       every image-tower parameter                 full
#   lora-reuse one LoRA adapter across every split         lora-reuse
#   lora       a LoRA adapter per split, merged in (O-LoRA) lora-merge
#
# One results directory per training method (logs/README.md); a trial run
# sets results_prefix to keep its results apart, under <prefix>/<method>.
#
# Every job fine-tunes (scripts/vision/finetune.sh) and then merges
# (scripts/vision/merge_comparison.sh) with merge_fns. Finished splits are
# skipped, so on checkpoints that already exist a job only merges.
#
# Merge only: for the variants in merge_only_variants, a job does not call
# finetune.sh at all. It checks that every split's checkpoint is there
# (src/check_checkpoints.py) and fails without training if one is missing,
# so the merges are guaranteed to read the checkpoints that exist — the ones
# the other methods in the same results directory were merged from.
#
# ImageNetR: the dataset's subsets must have been created beforehand
# (uv run python -m src.datasets.prepare_imagenetr); the jobs only read them,
# and the run stops before starting any job if they are not there.
#
# Parallelism: worker i owns GPU gpu_ids[i] and CPU cores
# [first_core + i*cores_per_worker, first_core + (i+1)*cores_per_worker),
# pinned with taskset, so its DataLoader workers and the CPU-heavy merges
# never compete with another worker's, and the cores below first_core are
# left to other users. Before each job a worker checks that no process is on
# its GPU, and waits (checking every gpu_wait_seconds) while one is, so it
# never shares a GPU with someone else's run. Fine-tuning
# therefore runs on one GPU per job (no DataParallel). Workers take jobs from
# a shared queue, longest first, so the GPUs stay busy until the queue is
# empty.
#
# Memory: a job whose line starts with one of heavy_jobs (e.g. "full 50": TIES
# on full fine-tuning at T=50 stacks fifty full-size task vectors, ~140 GB)
# goes to a queue of its own that only the first heavy_workers workers take,
# before they join the others on the rest. At most heavy_workers such jobs
# therefore run at once.
#
# A failing job does not stop the others; failures are listed at the end and
# the exit status is non-zero. Finished splits and result JSONs are skipped
# inside the Python scripts, so re-running resumes where it stopped.
#
# MAGMAX_BASE_DIR must be set: it is where checkpoints go (src/config.py), and
# it must hold checkpoints/ViT-B-16/zeroshot.pt (and the open_clip cache).
#
# Everything can be overridden from the environment, e.g.
#   variants="lora-reuse" n_splits_list="5" seeds="3" bash scripts/vision/run_parallel_experiment.sh
#   dry_run=1 bash scripts/vision/run_parallel_experiment.sh   # print the plan only

set -u

variants=${variants:-"full lora-reuse lora"}
n_splits_list=${n_splits_list:-"50 20 5"}  # longest first: T=50 has the most per-split overhead
seeds=${seeds:-"3 4 5"}
gpu_ids=${gpu_ids:-"0 1 2"}
cores_per_worker=${cores_per_worker:-8}
first_core=${first_core:-0}
gpu_wait_seconds=${gpu_wait_seconds:-600}
export merge_fns=${merge_fns:-"finetune magmax masked_magmax_with_targetdata"}
export similarity_metrics=${similarity_metrics:-"labels ot_embedded"}
export dataset=${dataset:-CIFAR100}
export epochs=${epochs:-10}
log_dir=${log_dir:-logs/runs/vision/lora_reuse}
# Results go to the training method's directory (full, lora-merge,
# lora-reuse; run_job below). Set results_prefix for a trial run, whose
# results then go under <prefix>/<method>: the results directory does not
# encode epochs, so a trial's result JSONs left in the method's directory
# would make the real run skip those evaluations. Before training a method
# again, move its earlier results to logs/legacy (logs/README.md).
# ft_log_prefix names the fine-tuning log directory (finetune.sh), with the
# variant's -lora / -lora-reuse suffix appended as before.
results_prefix=${results_prefix:-}
ft_log_prefix=${ft_log_prefix:-DEFAULT_NAME}
dry_run=${dry_run:-0}
heavy_jobs=${heavy_jobs:-}          # e.g. "full 50": job-line prefixes, separated by commas
heavy_workers=${heavy_workers:-1}
merge_only_variants=${merge_only_variants:-}  # e.g. "full": never train these, only merge
# Names this run's queue and status files, so the phases of one experiment
# (scripts/vision/launch_experiment.sh) can share a log_dir.
phase=${phase:-}

if [ -z "${MAGMAX_BASE_DIR:-}" ]; then
    echo "set MAGMAX_BASE_DIR (where checkpoints go; see src/config.py)" >&2
    exit 1
fi
if [ ! -e "${MAGMAX_BASE_DIR}/checkpoints/ViT-B-16/zeroshot.pt" ]; then
    echo "missing ${MAGMAX_BASE_DIR}/checkpoints/ViT-B-16/zeroshot.pt" >&2
    exit 1
fi
read -ra gpu_arr <<< "${gpu_ids}"
n_workers=${#gpu_arr[@]}
if [ $((first_core + n_workers * cores_per_worker)) -gt "$(nproc)" ]; then
    echo "cores ${first_core}-$((first_core + n_workers * cores_per_worker - 1)) exceed the $(nproc) cores available" >&2
    exit 1
fi

script_dir=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${log_dir}"
queue=${log_dir}/queue${phase:+.${phase}}
heavy_queue=${queue}.heavy
status=${log_dir}/status${phase:+.${phase}}

# Longest jobs first (full fine-tuning, then large n_splits), so no GPU is
# left with one long job after the others have run dry.
: > "${queue}"
for variant in ${variants}; do
    case ${variant} in full|lora-reuse|lora) ;; *) echo "unknown variant ${variant}" >&2; exit 1 ;; esac
done
for variant in ${merge_only_variants}; do
    case ${variant} in full|lora-reuse|lora) ;; *) echo "unknown merge-only variant ${variant}" >&2; exit 1 ;; esac
done
for variant in full lora-reuse lora; do
    [[ " ${variants} " == *" ${variant} "* ]] || continue
    for n_splits in ${n_splits_list}; do
        for seed in ${seeds}; do
            echo "${variant} ${n_splits} ${seed}" >> "${queue}"
        done
    done
done

# Move the heavy jobs to their own queue, keeping their order.
: > "${heavy_queue}"
if [ -n "${heavy_jobs}" ]; then
    if [ "${heavy_workers}" -lt 1 ] || [ "${heavy_workers}" -gt "${n_workers}" ]; then
        echo "heavy_workers must be between 1 and ${n_workers}" >&2
        exit 1
    fi
    IFS=, read -ra heavy_prefixes <<< "${heavy_jobs}"
    : > "${queue}.light"
    while read -r line; do
        dest=${queue}.light
        for prefix in "${heavy_prefixes[@]}"; do
            [[ "${line} " == "${prefix} "* ]] && dest=${heavy_queue}
        done
        echo "${line}" >> "${dest}"
    done < "${queue}"
    mv "${queue}.light" "${queue}"
fi

echo "======================================================================================"
echo "${phase:+phase ${phase}: }MAGMAX_BASE_DIR=${MAGMAX_BASE_DIR}"
echo "$(cat "${queue}" "${heavy_queue}" | wc -l) jobs on GPUs (${gpu_ids}), cores ${first_core}-$((first_core + n_workers * cores_per_worker - 1)) (${cores_per_worker} per GPU); logs: ${log_dir}/"
echo "dataset=${dataset} merge_fns=(${merge_fns}) similarity_metrics=(${similarity_metrics}) epochs=${epochs}"
echo "merge only (never trained): ${merge_only_variants:-none}"
echo "results: ${results_root:-logs/results}/vision/.../${results_prefix:+${results_prefix}/}{full,lora-merge,lora-reuse}/, fine-tuning logs: .../${ft_log_prefix}[-lora|-lora-reuse]/"
sed 's/^/  /' "${queue}"
if [ -s "${heavy_queue}" ]; then
    echo "heavy (${heavy_jobs}), run by the first ${heavy_workers} worker(s) only:"
    sed 's/^/  /' "${heavy_queue}"
fi
echo "======================================================================================"
if [ "${dry_run}" = "1" ]; then
    exit 0
fi
if [ "${dataset}" = "ImageNetR" ]; then
    # Opening the dataset raises unless the split and both subsets are in place.
    if ! uv run python -c 'from src.config import DATA_DIR
from src.datasets.imagenetr import _ImageNetR
for train in (True, False):
    _ImageNetR(DATA_DIR, train=train)'; then
        echo "ImageNetR is not prepared; run: uv run python -m src.datasets.prepare_imagenetr" >&2
        exit 1
    fi
fi
: > "${status}"

# Pop the first line of a queue file, under a lock shared by every worker.
pop_job() {
    local file=$1
    (
        flock 9
        line=$(head -n 1 "${file}")
        [ -n "${line}" ] && sed -i '1d' "${file}"
        echo "${line}"
    ) 9> "${queue}.lock"
}

run_job() {
    local variant=$1 n_splits=$2 seed=$3
    local finetune_mode lora_chain suffix method
    case ${variant} in
        full)       finetune_mode=full; lora_chain=merge; suffix="";          method=full ;;
        lora)       finetune_mode=lora; lora_chain=merge; suffix=-lora;       method=lora-merge ;;
        lora-reuse) finetune_mode=lora; lora_chain=reuse; suffix=-lora-reuse; method=lora-reuse ;;
    esac
    # Fine-tuning logs: the names finetune.sh picks by default for each
    # variant. Results: the training method's directory (merge.sh's default).
    if [[ " ${merge_only_variants} " == *" ${variant} "* ]]; then
        uv run python -m src.check_checkpoints "${variant}" "${dataset}" "${n_splits}" "${seed}" "${epochs}" || return 1
    else
        finetune_mode=${finetune_mode} lora_chain=${lora_chain} n_splits=${n_splits} seed=${seed} \
            dir_name=${ft_log_prefix}${suffix} bash "${script_dir}/finetune.sh" || return 1
    fi
    finetune_mode=${finetune_mode} lora_chain=${lora_chain} n_splits=${n_splits} seed=${seed} \
        dir_name=${results_prefix:+${results_prefix}/}${method} gpu_id=0 bash "${script_dir}/merge_comparison.sh" || return 1
}

# Number of processes on a GPU, whoever runs them (short options only:
# test/characterization/test_cli_surface.py checks every long option a script uses).
gpu_process_count() {
    nvidia-smi -i "$1" -q -d PIDS | grep -c "Process ID"
}

worker() {
    local i=$1
    local gpu=${gpu_arr[$i]}
    local first=$((first_core + i * cores_per_worker))
    local cores="${first}-$((first + cores_per_worker - 1))"
    while true; do
        local job=""
        [ "${i}" -lt "${heavy_workers}" ] && job=$(pop_job "${heavy_queue}")
        [ -z "${job}" ] && job=$(pop_job "${queue}")
        [ -z "${job}" ] && break
        while [ "$(gpu_process_count "${gpu}")" -gt 0 ]; do
            echo "$(date '+%F %T') [GPU ${gpu}] busy with another process; waiting ${gpu_wait_seconds}s before ${job}"
            sleep "${gpu_wait_seconds}"
        done
        read -r variant n_splits seed <<< "${job}"
        local log=${log_dir}/${variant}_${dataset}-${n_splits}_seed${seed}.log
        echo "$(date '+%F %T') [GPU ${gpu}, cores ${cores}] start ${job} (log: ${log})"
        # One GPU, visible as cuda:0; every thread pool sized to this worker's cores.
        if CUDA_VISIBLE_DEVICES=${gpu} OMP_NUM_THREADS=${cores_per_worker} \
            MKL_NUM_THREADS=${cores_per_worker} \
            taskset -c "${cores}" bash -c "$(declare -f run_job); script_dir=${script_dir}; results_prefix=${results_prefix}; ft_log_prefix=${ft_log_prefix}; merge_only_variants='${merge_only_variants}'; run_job ${job}" \
            >> "${log}" 2>&1; then
            result=ok
        else
            result=FAILED
        fi
        echo "$(date '+%F %T') [GPU ${gpu}] ${result} ${job}"
        echo "${result} ${job}" >> "${status}"
    done
}

pids=()
for i in "${!gpu_arr[@]}"; do
    worker "${i}" &
    pids+=($!)
done
for pid in "${pids[@]}"; do
    wait "${pid}"
done

echo "======================================================================================"
if grep -q '^FAILED' "${status}"; then
    echo "Failed jobs${phase:+ in phase ${phase}} (see ${log_dir}/<variant>_${dataset}-<n_splits>_seed<seed>.log):"
    grep '^FAILED' "${status}" | sed 's/^FAILED /  /'
    exit 1
fi
echo "All $(wc -l < "${status}") jobs finished."
