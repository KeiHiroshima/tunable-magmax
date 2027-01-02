"""Random-fill share of the ICPR implementation vs. the re-experiment (full
ViT-B-16, CIFAR100-{5,20,50}, lambda 0.5), both over the 86,192,640 elements
that are merged (image tower).

ICPR implementation: ~/magmax-masked .../merging_target_data_count_unaligned.
That merge (magmax-masked b74cce5 + counting) had no frozen-key skip, so its
logged num_unaligned also holds fills on the all-zero text-transformer tensors.
zero_text_random() recomputes those fills and they are subtracted:
on an all-zero (T, ...) tensor torch.topk makes task TSTAR[T] win every
element; its excess goes to task 1 (torch.max over zeros -> first index),
task 2 takes its share as "aligned" and every other task's share is filled at
random. Checked against a rerun of that code on the ICPR checkpoints (T=5/20/50).

Usage: uv run python postprocessing/icpr_random_assignment.py
"""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

MERGED = 86192640
# Text transformer of ViT-B-16 (CLIP): 12 layers x these 12 tensors.
ZERO_TEXT = [512, 512, 786432, 1536, 262144, 512, 512, 512, 1048576, 2048, 1048576, 512] * 12
TSTAR = {5: 2, 20: 12, 50: 33}
ICPR = Path.home() / (
    "magmax-masked/logs/ViT-B-16/sequential_finetuning/class_incremental/"
    "merging_target_data_count_unaligned"
)
RERUN = Path("logs/results-nn/vision/ViT-B-16/sequential_finetuning/class_incremental/full")
METRICS = ["labels", "ot_embedded", "cosine_embedded", "mmd_embedded"]


def budgets(n, w):
    b = [int(n * x) for x in w]
    for i in range(n - sum(b)):
        b[i % len(b)] += 1
    return b


def zero_text_random(w):
    t = TSTAR[len(w)]
    total = 0
    for n in ZERO_TEXT:
        b = budgets(n, w)
        if b[t] < n:
            total += n - b[0] - b[1] - b[t]
    return total


def rows():
    for f in ICPR.glob("CIFAR100-*/taskseq_A/merge_max_abs_masked_with_targetdata/*/*lambda0.5_*.json"):
        d = json.loads(f.read_text())
        random_fills = sum(d["num_unaligned"].values()) - zero_text_random(d["weights_each_task"])
        assert random_fills >= 0, f
        yield "ICPR", f.parts[-5], f.parts[-2], random_fills / MERGED
    for f in RERUN.glob("CIFAR100-*/taskseq_A/masked_magmax_with_targetdata/*/*lambda0.5_*.json"):
        d = json.loads(f.read_text())
        if "overall_accuracy" not in d:
            continue
        assert d["num_params_all"] == 149620737, f
        yield "rerun", f.parts[-5], f.parts[-2], sum(d["num_unaligned"].values()) / MERGED


def main():
    g = defaultdict(list)
    for src, bench, metric, r in rows():
        g[(metric, src)].append(r)
        g[(metric, src, bench)].append(r)
    pct = lambda x: f"{100 * x:.3g}"
    print("| metric | impl. | n | zero% | mean% | median% | max% |\n|---|---|---|---|---|---|---|")
    for m in METRICS:
        for s in ("ICPR", "rerun"):
            v = g[(m, s)]
            if v:
                print(f"| {m} | {s} | {len(v)} | {pct(sum(x == 0 for x in v) / len(v))} "
                      f"| {pct(st.mean(v))} | {pct(st.median(v))} | {pct(max(v))} |")


if __name__ == "__main__":
    main()
