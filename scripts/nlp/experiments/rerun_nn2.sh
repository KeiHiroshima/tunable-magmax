# N2 of docs/rerun_nn2_plan.md (zeus03): LSB after the random-fill fix and
# the 1/3 ratio of targets 11-15, for the three settings in table 5. Merge
# only (finetune=0), in the base directory scripts/nlp/setup_rerun_base_dir.sh
# builds: Tunable MAGMAX is evaluated on every target; the other methods'
# results are copied there except targets 11-15, so only those are evaluated
# (and their full-test-set results are skipped). Copy the results to
# logs/results-nn/nlp/ afterwards (plan §4).
# Sourced by scripts/nlp/launch_experiment.sh.

export MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_nn2
export MAGMAX_OLORA_DATA_DIR=/home/KeiHiroshima/O-LoRA/CL_Benchmark
export datasets=LSB
export orders_LSB="4 5 6"
export seeds="3 4 5"
export epochs=1
export target_config=target_data_config_lsb
export variants="t5-base:full t5-base:lora-reuse t5-large:lora-reuse"
export finetune=0
export merge_fns="finetune random_mix average ties magmax masked_magmax_with_targetdata weighted_ties_with_targetdata"
# All three GPUs, seven cores each (cores 3-23; 0-2 are left to others).
export gpu_ids="0 1 2"
export first_core=3
export cores_per_worker=7
# Two phases. TIES and Tunable TIES on t5-base full fine-tuning peaked at
# 128 GB in the tunable_ties experiment, so those jobs run one at a time;
# the LoRA-reuse jobs (at most 76 GB) run three at once.
phases=(
    "full variants='t5-base:full' gpu_ids=0"
    "reuse variants='t5-base:lora-reuse t5-large:lora-reuse'"
)
export log_dir=logs/runs/nlp/rerun_nn2
