# zeus03's QuickGELU base directory (docs/additional_experiments_plan.md §3.2):
# ImageNet-R (R1-R3). zeroshot.pt is the ICPR version's (QuickGELU); the
# open_clip cache is the one with open_clip 3.3.0's weights; zeroshot_unpacked.pt
# is made from that zeroshot.pt. Set up on 2026-12-09; running this again
# only checks it. Sourced by setup_base_dir.sh.

base_dir=/mnt/ssd/KeiHiroshima/tunable_magmax_qg
links=(
    "zeroshot.pt|/mnt/ssd/KeiHiroshima/magmax_offline/checkpoints/ViT-B-16/zeroshot.pt"
    "cachedir|/mnt/ssd/KeiHiroshima/tunable_magmax/checkpoints/ViT-B-16/cachedir"
)
create_unpacked=1
# The ImageNet-R runs (R1-R3) are already writing here, using the space and
# the GPUs, so those two checks are off; the memory one still applies.
min_free_gb=0
min_mem_gb=256
free_gpus=""
