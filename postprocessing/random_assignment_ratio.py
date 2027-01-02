"""Share of merged elements that Tunable MAGMAX assigned at random.

ratio = sum(num_unaligned) / (number of elements the merge actually touches)

num_unaligned counts the elements handed out by the final random fill
(Algorithm 1 line 12). The logged num_params_all also counts keys that are
never merged (all-zero task vectors), so it is replaced by the merged count:
  full ViT-B-16: 149,620,737 -> 86,192,640 (image tower only; the text tower
                 is frozen and never merged)
  t5-base:       296,926,464 -> 198,229,248 (the frozen tied embedding is
                 stored under 4 keys)
LoRA(-reuse) logs already count only the merged q,v deltas.

Usage:
  uv run python postprocessing/random_assignment_ratio.py logs/results-nn [--merge-benchmarks]
  uv run python postprocessing/random_assignment_ratio.py \
      ~/magmax-masked/logs/ViT-B-16/sequential_finetuning/class_incremental/merging_target_data_cameraready
"""

import argparse
import ast
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

MERGED_NUMEL = {149620737: 86192640, 296926464: 198229248}
DROP_PARTS = ("sequential_finetuning", "class_incremental")
DROP_PREFIXES = ("taskseq_", "ft-pattern", "merge_max_abs", "masked_magmax")


def _load(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def group_key(path: Path, root: Path, merge_benchmarks: bool) -> str:
    parts = path.relative_to(root).parent.parts
    return "/".join(
        p
        for p in parts
        if p not in DROP_PARTS
        and not p.startswith(DROP_PREFIXES)
        and not (merge_benchmarks and re.fullmatch(r"(CIFAR100|ImageNetR)-\d+", p))
    )


def collect(root: Path, lam: str, merge_benchmarks: bool):
    groups = defaultdict(list)
    for f in sorted(root.rglob("*.json")):
        if "trial" in f.parts or (f"lambda{lam}_" not in f.name and "lambda" in f.name):
            continue
        d = json.loads(f.read_text())
        # Files of a run still in progress hold the diagnostics but no accuracy.
        if "num_unaligned" not in d or "overall_accuracy" not in d:
            continue
        n_all = int(d["num_params_all"])
        ratio = sum(_load(d["num_unaligned"]).values()) / MERGED_NUMEL.get(n_all, n_all)
        groups[group_key(f, root, merge_benchmarks)].append(ratio)
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--lam", default="0.5", help="scaling coefficient of the vision files")
    ap.add_argument("--merge-benchmarks", action="store_true", help="one row per setting and metric")
    args = ap.parse_args()

    groups = collect(args.root.expanduser(), args.lam, args.merge_benchmarks)
    print(f"{'group':50s} {'n':>5} {'zero%':>7} {'mean%':>7} {'median%':>8} {'max%':>7}")
    rows = list(groups.items()) + [("ALL", [r for rs in groups.values() for r in rs])]
    for key, rs in sorted(rows[:-1]) + rows[-1:]:
        print(
            f"{key:50s} {len(rs):5d} {100 * sum(r == 0 for r in rs) / len(rs):7.3g} "
            f"{100 * st.mean(rs):7.3g} {100 * st.median(rs):8.3g} {100 * max(rs):7.3g}"
        )


if __name__ == "__main__":
    main()
