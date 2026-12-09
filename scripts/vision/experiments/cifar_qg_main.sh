# C1 of docs/additional_experiments_plan.md (zeus01): CIFAR-100 with
# QuickGELU CLIP. full is fine-tuned again (the 2026-11 full runs trained in
# GELU); lora-reuse merges the adapters trained in 2026-11 (already QuickGELU,
# linked into the base dir, plan §3.3). Merged with finetune, MAGMAX and
# Tunable MAGMAX (Label, OT). C2-C5 merge the full checkpoints this trains.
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
export merge_only_variants="lora-reuse"
export n_splits_list="50 20 5"
export merge_fns="finetune magmax masked_magmax_with_targetdata"
export similarity_metrics="labels ot_embedded"
# zeus01: all three GPUs, eight cores each.
export gpu_ids="0 1 2"
export first_core=0
export cores_per_worker=8
export log_dir=logs/runs/vision/cifar_qg_main
