# ImageNet-R version of the lora_reuse experiment (docs/imagenetr_plan.md):
# full fine-tuning vs one LoRA adapter reused across splits, merged without
# merging / with MAGMAX / with Tunable MAGMAX.
#
# Only lora-reuse runs here, fine-tuned and then merged. full's results for
# these methods are the paper's, reused as they are (placed under
# logs/results/vision/.../full/ImageNetR-<T>/; docs/imagenetr_plan.md §2.1),
# so full has no job: it would only load every checkpoint to skip every
# environment. Before launching, prepare the machine (docs/imagenetr_plan.md
# §2) and run
#   uv run python -m src.datasets.prepare_imagenetr
# Sourced by scripts/vision/launch_experiment.sh.

export MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax
export MAGMAX_DATA_DIR=/mnt/ssd/KeiHiroshima/data
export variants="lora-reuse"
export merge_only_variants=""
export n_splits_list="50 20 5"
export seeds="3 4 5"
export epochs=10
export dataset=ImageNetR
export merge_fns="finetune magmax masked_magmax_with_targetdata"
export similarity_metrics="labels ot_embedded"
export target_config=target_data_config
# Resources (zeus03): GPU 0 and cores 0-7 are left to other users; two
# workers on GPUs 1 and 2, pinned to cores 8-15 and 16-23.
export gpu_ids="1 2"
export first_core=8
export cores_per_worker=8
# Results go to the training method's directory (lora-reuse), next to
# CIFAR-100's under their own ImageNetR-<T> directories.
export results_prefix=
export ft_log_prefix=DEFAULT_NAME
export log_dir=logs/runs/vision/imagenetr_lora_reuse
