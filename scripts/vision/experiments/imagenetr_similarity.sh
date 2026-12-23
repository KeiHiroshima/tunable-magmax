# R4 of docs/additional_experiments_plan.md (zeus03): the Cos and MMD
# preference vectors on ImageNet-R, for Tunable MAGMAX and Tunable TIES, on
# full fine-tuning and LoRA reuse (ICPR table 4 for every setting). Merge
# only, from the checkpoints R1 trained.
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
export merge_only_variants="full lora-reuse"
export n_splits_list="50 20 5"
export merge_fns="masked_magmax_with_targetdata weighted_ties_with_targetdata"
export similarity_metrics="cosine_embedded mmd_embedded"
# zeus03: all three GPUs, eight cores each. A job waits while another
# process is on its GPU.
export gpu_ids="0 1 2"
export first_core=0
export cores_per_worker=8
export heavy_jobs=""
export heavy_workers=1
# Two phases, as for imagenetr_tunable_ties.sh: TIES on full fine-tuning
# holds ~86 GB at T=20 (two at once fit in zeus03's 376 GB) and peaks at
# 216 GB at T=50 (so alone, on GPU 0).
phases=(
    "small n_splits_list='20 5' heavy_jobs='full 20' heavy_workers=2"
    "large n_splits_list=50 gpu_ids=0"
)
export log_dir=logs/runs/vision/imagenetr_similarity
