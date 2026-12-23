# C4 of docs/additional_experiments_plan.md (zeus01): Tunable MAGMAX with the
# Cos and MMD preference vectors on CIFAR-100 full fine-tuning (table 7; Label
# and OT come from C1). Merge only. Launch after C1.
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
export variants="full"
export merge_only_variants="full"
export n_splits_list="50 20 5"
export merge_fns="masked_magmax_with_targetdata"
export similarity_metrics="cosine_embedded mmd_embedded"
# zeus01: all three GPUs, eight cores each.
export gpu_ids="0 1 2"
export first_core=0
export cores_per_worker=8
export log_dir=logs/runs/vision/cifar_qg_similarity
