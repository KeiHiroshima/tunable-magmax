# C5 of docs/additional_experiments_plan.md (zeus01): the number of tasks M a
# target environment mixes (figure 4), on CIFAR-100-20 full fine-tuning with
# configs/target_data_config_split20.json (M = 1, 2, 3, 5, 10, 20). Its
# results go under ablation_num_tasks/, to keep the M runs apart (that
# config's target ids are 201-218, so they would not collide with the main
# config's 1-26 in full/ either). Merge only. Launch after C1.
# Sourced by scripts/vision/launch_experiment.sh.

export MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg
export MAGMAX_DATA_DIR=/mnt/ssd/KeiHiroshima/data
export results_root=logs/results-nn
export seeds="3 4 5"
export epochs=10
export target_config=target_data_config
export results_prefix=
export ft_log_prefix=DEFAULT_NAME
export target_config=target_data_config_split20
export results_prefix=ablation_num_tasks
export dataset=CIFAR100
export variants="full"
export merge_only_variants="full"
export n_splits_list=20
export merge_fns="magmax masked_magmax_with_targetdata"
export similarity_metrics="labels ot_embedded"
# zeus01: all three GPUs, eight cores each.
export gpu_ids="0 1 2"
export first_core=0
export cores_per_worker=8
export log_dir=logs/runs/vision/cifar_qg_num_tasks
