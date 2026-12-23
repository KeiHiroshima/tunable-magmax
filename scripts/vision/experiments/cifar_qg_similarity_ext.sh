# C6 of docs/additional_experiments_plan.md (zeus01): the Cos and MMD
# preference vectors everywhere on CIFAR-100 that C4 (cifar_qg_similarity.sh)
# did not cover: Tunable TIES on full fine-tuning, and Tunable MAGMAX and
# Tunable TIES on LoRA reuse (ICPR table 4 for every setting). Merge only,
# from the checkpoints C1 trained (full) and linked (lora-reuse).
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
export merge_only_variants="full lora-reuse"
export n_splits_list="50 20 5"
export merge_fns="masked_magmax_with_targetdata weighted_ties_with_targetdata"
export similarity_metrics="cosine_embedded mmd_embedded"
# zeus01: all three GPUs, eight cores each. A job waits while another
# process is on its GPU, so GPUs another user holds are used once free.
export gpu_ids="0 1 2"
export first_core=0
export cores_per_worker=8
export heavy_jobs=""
export heavy_workers=1
# Full fine-tuning's Tunable MAGMAX with Cos/MMD is already in (C4), so its
# phases merge Tunable TIES only: a merge whose targets are all finished
# still loads every task vector before skipping them. TIES on full
# fine-tuning holds ~86 GB at T=20 (at most two at once) and peaks at 216 GB
# at T=50 (alone), as in cifar_qg_ties.sh. The large phases use GPU 2, the
# one free when this was planned.
phases=(
    "lora_small variants=lora-reuse n_splits_list='20 5'"
    "full_small variants=full merge_fns=weighted_ties_with_targetdata n_splits_list='20 5' heavy_jobs='full 20' heavy_workers=2"
    "lora_large variants=lora-reuse n_splits_list=50 gpu_ids=2"
    "full_large variants=full merge_fns=weighted_ties_with_targetdata n_splits_list=50 gpu_ids=2"
)
export log_dir=logs/runs/vision/cifar_qg_similarity_ext
