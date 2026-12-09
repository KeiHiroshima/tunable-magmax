# N1 of docs/additional_experiments_plan.md: Rand Mix and Average for the
# LoRA-reuse runs on LSB (t5-base and t5-large), the two baselines table 5
# still lacks. The adapters were trained by the tunable_ties experiment, so
# nothing is fine-tuned (finetune=0); each job only merges. T5 has no
# GELU/QuickGELU question, so this does not wait for the vision changes.
# Results are written beside the checkpoints; copy them to
# logs/results-nn/nlp/ afterwards (plan §3.7).
# Sourced by scripts/nlp/launch_experiment.sh.
#
# GPU 0 and cores 0-7 are left to other users: two workers, on GPUs 1 and 2,
# pinned to cores 8-15 and 16-23.

export MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax
export MAGMAX_OLORA_DATA_DIR=/home/KeiHiroshima/O-LoRA/CL_Benchmark
export datasets=LSB
export orders_LSB="4 5 6"
export seeds="3 4 5"
export epochs=1
export target_config=target_data_config_lsb
export variants="t5-base:lora-reuse t5-large:lora-reuse"
export finetune=0
export merge_fns="random_mix average"
export gpu_ids="1 2"
export first_core=8
export cores_per_worker=8
export log_dir=logs/runs/nlp/lora_reuse_baselines
