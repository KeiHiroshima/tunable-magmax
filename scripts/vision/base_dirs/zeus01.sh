# zeus01's QuickGELU base directory (docs/additional_experiments_plan.md §3.3):
# CIFAR-100 (C1-C5). The zero-shot model and open_clip cache are the ones the
# 2026-11 runs used (zeroshot.pt from the old environment, QuickGELU), and
# the 2026-11 LoRA-reuse adapters, trained on that QuickGELU base, are reused
# as they are. Full fine-tuning is not linked: it is trained again, because
# the 2026-11 full runs trained in GELU. Sourced by setup_base_dir.sh.

base_dir=/mnt/ssd/KeiHiroshima/tunable_magmax_qg
old=/mnt/ssd/KeiHiroshima/tunable_magmax/checkpoints/ViT-B-16
icpr=/mnt/ssd/KeiHiroshima/magmax_offline/checkpoints/ViT-B-16
links=(
    "zeroshot.pt|${icpr}/zeroshot.pt"
    "cachedir|${icpr}/cachedir"
    "zeroshot_unpacked.pt|${old}/zeroshot_unpacked.pt"
    "sequential_finetuning/class_incremental/CIFAR100-5-lora-reuse|${old}/sequential_finetuning/class_incremental/CIFAR100-5-lora-reuse"
    "sequential_finetuning/class_incremental/CIFAR100-20-lora-reuse|${old}/sequential_finetuning/class_incremental/CIFAR100-20-lora-reuse"
    "sequential_finetuning/class_incremental/CIFAR100-50-lora-reuse|${old}/sequential_finetuning/class_incremental/CIFAR100-50-lora-reuse"
)
create_unpacked=0
# Full fine-tuning's CIFAR-100 checkpoints are ~130 GB; TIES on full
# fine-tuning at T=50 peaks at 216 GB (measured on zeus01).
min_free_gb=150
min_mem_gb=256
free_gpus="0 1 2"
