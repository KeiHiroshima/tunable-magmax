# R6 of docs/rerun_nn2_plan.md (zeus03): Tunable MAGMAX after the random-fill
# fix on ImageNet-R, OT and MMD (the similarity comparison).
# Merge only, from the checkpoints the earlier runs trained; the other
# methods' results are copied from logs/results-nn-v1 (plan §5.1).
# Sourced by scripts/vision/launch_experiment.sh.

export MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg
export MAGMAX_DATA_DIR=/mnt/ssd/KeiHiroshima/data
export results_root=logs/results-nn
export seeds="3 4 5"
export epochs=10
export ft_log_prefix=DEFAULT_NAME
export target_config=target_data_config
export results_prefix=
export dataset=ImageNetR
export variants="full lora-reuse"
export merge_only_variants="full lora-reuse"
export n_splits_list="50 20 5"
export merge_fns="masked_magmax_with_targetdata"
export similarity_metrics="ot_embedded mmd_embedded"
# All three GPUs, eight cores each. Tunable MAGMAX on full fine-tuning at
# T=50 fits three at once (R1, C1).
export gpu_ids="0 1 2"
export first_core=0
export cores_per_worker=8
export log_dir=logs/runs/vision/imagenetr_nn2_similarity
