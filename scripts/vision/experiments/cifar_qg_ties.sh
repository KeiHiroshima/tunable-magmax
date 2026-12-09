# C2 of docs/additional_experiments_plan.md (zeus01): TIES and Tunable TIES
# (Label, OT) on CIFAR-100 with QuickGELU CLIP, merged from the checkpoints C1
# trained (full) and linked (lora-reuse). Merge only. Launch after C1.
# Sourced by scripts/vision/launch_experiment.sh.

export MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg
export MAGMAX_DATA_DIR=/mnt/ssd/KeiHiroshima/data
export results_root=logs/results-nn
export seeds="3 4 5"
export epochs=10
export target_config=target_data_config
export results_prefix=
export ft_log_prefix=DEFAULT_NAME
export dataset=CIFAR100
export variants="full lora-reuse"
export merge_only_variants="full lora-reuse"
export n_splits_list="50 20 5"
export merge_fns="ties weighted_ties_with_targetdata"
export similarity_metrics="labels ot_embedded"
# zeus01: all three GPUs, eight cores each.
export gpu_ids="0 1 2"
export first_core=0
export cores_per_worker=8
export heavy_jobs=""
export heavy_workers=1
# Two phases, as for tunable_ties.sh: TIES on full fine-tuning holds ~86 GB
# at T=20 (so at most two at once) and peaks at 216 GB at T=50 (so alone).
phases=(
    "small n_splits_list='20 5' heavy_jobs='full 20' heavy_workers=2"
    "large n_splits_list=50 gpu_ids=0"
)
export log_dir=logs/runs/vision/cifar_qg_ties
