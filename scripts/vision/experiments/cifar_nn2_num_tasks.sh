# C9 of docs/rerun_nn2_plan.md (zeus01): Tunable MAGMAX after the random-fill
# fix, Label and Cos, against the number of tasks M a target environment
# mixes (CIFAR-100-20 full fine-tuning, target ids 201-218).
# Merge only, from the checkpoints the earlier runs trained; the other
# methods' results are copied from logs/results-nn-v1 (plan §5.1).
# Sourced by scripts/vision/launch_experiment.sh.

export MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg
export MAGMAX_DATA_DIR=/mnt/ssd/KeiHiroshima/data
export results_root=logs/results-nn
export seeds="3 4 5"
export epochs=10
export ft_log_prefix=DEFAULT_NAME
export target_config=target_data_config_split20
export results_prefix=ablation_num_tasks
export dataset=CIFAR100
export variants="full"
export merge_only_variants="full"
export n_splits_list="20"
export merge_fns="masked_magmax_with_targetdata"
export similarity_metrics="labels cosine_embedded"
# All three GPUs, seven cores each (cores 3-23; 0-2 are left to others).
# Tunable MAGMAX fits three at once: its merge on ImageNetR-50 full
# fine-tuning peaked at 31 GB (2027-01-02).
export gpu_ids="0 1 2"
export first_core=3
export cores_per_worker=7
export log_dir=logs/runs/vision/cifar_nn2_num_tasks
