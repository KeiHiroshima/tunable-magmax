# R1 of docs/additional_experiments_plan.md (zeus03): ImageNet-R with
# QuickGELU CLIP (plan B: nothing from the ICPR version). Both full and
# lora-reuse are fine-tuned, then merged with finetune, MAGMAX and Tunable
# MAGMAX (Label, OT). R2 and R3 merge the checkpoints this trains. Before
# launching, prepare zeus03 (plan §3.2).
# Sourced by scripts/vision/launch_experiment.sh.

export MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg
export MAGMAX_DATA_DIR=/mnt/ssd/KeiHiroshima/data
export results_root=logs/results-nn
export seeds="3 4 5"
export epochs=10
export target_config=target_data_config
export results_prefix=
export ft_log_prefix=DEFAULT_NAME
export dataset=ImageNetR
export variants="full lora-reuse"
export merge_only_variants=""
export n_splits_list="50 20 5"
export merge_fns="finetune magmax masked_magmax_with_targetdata"
export similarity_metrics="labels ot_embedded"
# zeus03: all three GPUs (GPU 0 cleared for use on 2026-12-10), eight cores
# each. A job still waits while another process is on its GPU.
export gpu_ids="0 1 2"
export first_core=0
export cores_per_worker=8
export log_dir=logs/runs/vision/imagenetr_lora_reuse
