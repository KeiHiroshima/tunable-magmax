# C7 of docs/additional_experiments_plan.md (zeus01): C5 with the Cos
# preference vector. The number of tasks M a target environment mixes, on
# CIFAR-100-20 full fine-tuning, for Tunable MAGMAX (Cos) only. C5 (cifar_qg_num_tasks.sh) ran MAGMAX, Label and OT; this adds
# Cos for the figure's Cos version (postprocessing/plot_num_tasks_nn.py).
# Same settings as C5 apart from merge_fns, similarity_metrics and log_dir.
# Merge only: needs C1's CIFAR100-20 full checkpoints, which only zeus01 has.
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
export n_splits_list=20
export merge_fns="masked_magmax_with_targetdata"
export similarity_metrics="cosine_embedded"
# zeus01: all three GPUs, eight cores each.
export gpu_ids="0 1 2"
export first_core=0
export cores_per_worker=8
export log_dir=logs/runs/vision/cifar_qg_num_tasks_cos
