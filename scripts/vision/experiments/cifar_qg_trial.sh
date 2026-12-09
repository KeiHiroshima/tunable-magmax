# Trial of C1 on zeus01 (docs/additional_experiments_plan.md §3.5): the C1
# settings on CIFAR-100-5, seed 3 only, with every compared method, before
# launching C1-C5. Results go under trial/ so the real runs do not skip them;
# the checkpoints it trains are the real ones (same settings), so C1 reuses
# them. Sourced by scripts/vision/launch_experiment.sh.

export MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg
export MAGMAX_DATA_DIR=/mnt/ssd/KeiHiroshima/data
export results_root=logs/results-nn
export seeds=3
export epochs=10
export target_config=target_data_config
export results_prefix=trial
export ft_log_prefix=trial
export dataset=CIFAR100
export variants="full lora-reuse"
export merge_only_variants="lora-reuse"
export n_splits_list=5
export merge_fns="finetune magmax masked_magmax_with_targetdata ties weighted_ties_with_targetdata random_mix average"
export similarity_metrics="labels ot_embedded"
export gpu_ids="0 1"
export first_core=0
export cores_per_worker=8
export log_dir=logs/runs/vision/cifar_qg_trial
