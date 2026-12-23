#!/usr/bin/env python
"""Aggregate every result of the Neural Networks reruns (logs/results-nn/,
docs/additional_experiments_plan.md) into the paper's tables.

    uv run python postprocessing/aggregate_results_nn.py

Reads (all under logs/results-nn/):
    vision/ViT-B-16/sequential_finetuning/class_incremental/
        {full,lora-reuse}/{CIFAR100,ImageNetR}-{5,20,50}/taskseq_A/   main comparison
        full/CIFAR100-{5,20,50}/taskseq_A/                            + Cos / MMD (similarity)
        ablation_num_tasks/full/CIFAR100-20/taskseq_A/                M ablation
        alpha_icpr/CIFAR100-{5,20,50}/taskseq_{A,B,C}/acc_*.csv        alpha (ICPR version)
    nlp/{t5-base/{LSB,LSB-lora-reuse},t5-large/LSB-lora-reuse}/       NLP

Writes (every accuracy in %, three significant figures: 0.848 -> 84.8):
    logs/summaries/results-nn/   one CSV per table (logs/ is not tracked)
    docs/results_nn_tables.md    every table, in Markdown (tracked)

Vision tables use build_comparison_table.py's aggregation: per seed, the
mean over a mixing ratio's variants; then mean ± std over seeds 3-5;
"Average" is the per-seed mean of the ratio columns, reduced the same way.
The all-tasks environment (target 26) is left out. NLP uses
aggregate_nlp_logs.py's (per seed, the mean over a column's targets and the
three orders; then mean ± std over seeds).
"""

import csv
import statistics as st
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_comparison_table import build_comparison_table  # noqa: E402
from results import COMPETITOR_ALL_DICT, load_target_data_config, vision_result_path  # noqa: E402

RESULTS = REPO_ROOT / "logs" / "results-nn"
VISION = RESULTS / "vision" / "ViT-B-16" / "sequential_finetuning" / "class_incremental"
OUT = REPO_ROOT / "logs" / "summaries" / "results-nn"
DOC = REPO_ROOT / "docs" / "results_nn_tables.md"
SEEDS = [3, 4, 5]
LAMBDA = 0.5

MAIN = [
    "finetune", "random_mix", "average", "ties", "magmax",
    "masked_magmax_with_targetdata-labels", "masked_magmax_with_targetdata-ot_embedded",
    "weighted_ties_with_targetdata-labels", "weighted_ties_with_targetdata-ot_embedded",
]
SIMILARITY = [
    "magmax",
    "masked_magmax_with_targetdata-labels", "masked_magmax_with_targetdata-ot_embedded",
    "masked_magmax_with_targetdata-cosine_embedded", "masked_magmax_with_targetdata-mmd_embedded",
]
NUM_TASKS = ["magmax", "masked_magmax_with_targetdata-labels", "masked_magmax_with_targetdata-ot_embedded"]
NLP_METHODS = [
    "finetune", "random_mix", "average", "ties", "magmax",
    "masked_magmax_with_targetdata", "weighted_ties_with_targetdata",
]
NLP_SETTINGS = [("t5-base", "LSB", "t5-base 全パラ"), ("t5-base", "LSB-lora-reuse", "t5-base LoRA reuse"),
                ("t5-large", "LSB-lora-reuse", "t5-large LoRA reuse")]


def pct(mean: float, std: float) -> str:
    """Accuracy as a percentage with three significant figures (0.848 -> 84.8),
    the std to the same decimal place."""
    return f"{100 * mean:.1f} ± {100 * std:.1f}"


def to_pct(table: pd.DataFrame) -> pd.DataFrame:
    """build_comparison_table's "0.848 ± 0.002" cells as "84.8 ± 0.2". Its
    three decimals are exactly one decimal in %, so nothing is rounded twice."""

    def cell(text: str) -> str:
        mean, std = (float(x) for x in text.split("±"))
        return pct(mean, std)

    return table.map(cell)


def vision_table(results_db: Path, competitors: list[str], target_config: str) -> pd.DataFrame:
    configs = load_target_data_config(str(REPO_ROOT / "configs" / f"{target_config}.json"))
    return to_pct(build_comparison_table(
        vision_result_path(str(results_db), LAMBDA),
        {k: COMPETITOR_ALL_DICT[k] for k in competitors},
        configs,
        SEEDS,
    ))


def markdown(table: pd.DataFrame, columns=None) -> str:
    """Markdown with the best mean of each column in bold."""
    columns = columns or list(table.columns)
    means = {c: table[c].map(lambda s: float(s.split("±")[0])) for c in table.columns}
    lines = ["| 手法 | " + " | ".join(columns) + " |", "|" + "---|" * (len(columns) + 1)]
    for method, row in table.iterrows():
        cells = []
        for c in table.columns:
            m, s = [x.strip() for x in row[c].split("±")]
            cells.append(f"**{m}** ± {s}" if float(m) == means[c].max() else f"{m} ± {s}")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def alpha_table() -> pd.DataFrame:
    """ICPR alpha runs: accuracy on the first and the last task of the model
    merged after the last task (the last row of each acc_*.csv), mean ± std
    over seeds, per T, task order and alpha (finetune for reference)."""
    rows = []
    for T in (5, 20, 50):
        for seq in ("A", "B", "C"):
            d = VISION / "alpha_icpr" / f"CIFAR100-{T}" / f"taskseq_{seq}"
            variants = [("finetune", "acc_finetune_seed{s}.csv")] + [
                (f"alpha={a}", f"acc_merge_max_abs_masked_lambda1.0_task-agnostic_alpha{a}_seed{{s}}.csv")
                for a in ("0.0", "0.3", "0.5", "1.0", "1.5", "2.0")
            ]
            for name, pattern in variants:
                first, last = [], []
                for s in SEEDS:
                    with open(d / pattern.format(s=s)) as f:
                        final = list(csv.reader(f))[-1]
                    first.append(float(final[0]))
                    last.append(float(final[T - 1]))
                rows.append({
                    "T": T, "task_order": seq, "method": name,
                    "first_task": pct(st.mean(first), st.stdev(first)),
                    "last_task": pct(st.mean(last), st.stdev(last)),
                })
    return pd.DataFrame(rows)


def nlp_tables() -> dict[str, pd.DataFrame]:
    """aggregate_nlp_logs.py over logs/results-nn/nlp, pooled over orders."""
    out = OUT / "nlp" / "aggregate_nlp_logs.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "postprocessing" / "aggregate_nlp_logs.py"),
         "--root", str(RESULTS / "nlp"), "--methods", ",".join(NLP_METHODS),
         "--scopes", "LSB,LSB-lora-reuse", "--out", str(out)],
        check=True, stdout=subprocess.DEVNULL,
    )
    long = pd.read_csv(out)
    long = long[long["order"] == "all"]
    tables = {}
    for model, scope, label in NLP_SETTINGS:
        part = long[(long["model"] == model) & (long["setting"] == scope)]
        cell = part.assign(v=[pct(m, s) for m, s in zip(part["mean"], part["std"])])
        table = cell.pivot(index="method", columns="column", values="v")
        order = [COMPETITOR_ALL_DICT[m] for m in NLP_METHODS]
        cols = [c for c in table.columns if c != "Average"] + ["Average"]
        tables[(label, f"{model}_{scope}")] = table.reindex(order)[cols]
    return tables


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = [
        "# 再実験の集計表（Neural Networks 版）",
        "",
        "`postprocessing/aggregate_results_nn.py` が `logs/results-nn/` から生成した。手で編集しない。"
        "集計の方法、生データの場所、手順は [results_nn_summary.md](results_nn_summary.md)。",
        "",
        "値はすべて精度（%）。有効数字 3 桁（小数 1 桁）で、標準偏差も同じ桁まで示す。seed 3〜5 の平均 ± 標準偏差。"
        "太字は各列の最大値（表示している値で比べたもの）。",
        "",
    ]

    doc.append("## 1. 主な比較（画像。混合比ごと）\n")
    averages = {}
    for dataset in ("CIFAR100", "ImageNetR"):
        for variant, vlabel in (("full", "全パラ"), ("lora-reuse", "LoRA reuse")):
            for T in (5, 20, 50):
                table = vision_table(VISION / variant / f"{dataset}-{T}" / "taskseq_A", MAIN, "target_data_config")
                path = OUT / "vision" / "main" / f"{variant}_{dataset}-{T}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                table.to_csv(path)
                averages[(dataset, variant, T)] = table["Average"]
                doc += [f"### {dataset}-{T}（{vlabel}）\n", markdown(table), ""]

    doc.append("## 2. 主な比較の平均の列（画像）\n")
    for variant, vlabel in (("full", "全パラ"), ("lora-reuse", "LoRA reuse")):
        cols = {f"{d}-{T}": averages[(d, variant, T)] for d in ("CIFAR100", "ImageNetR") for T in (5, 20, 50)}
        table = pd.DataFrame(cols)
        table.to_csv(OUT / "vision" / "main" / f"average_{variant}.csv")
        doc += [f"### {vlabel}\n", markdown(table), ""]

    doc.append("## 3. 類似度の比較（CIFAR-100、全パラ。表 7）\n")
    sim = {}
    for T in (5, 20, 50):
        table = vision_table(VISION / "full" / f"CIFAR100-{T}" / "taskseq_A", SIMILARITY, "target_data_config")
        path = OUT / "vision" / "similarity" / f"CIFAR100-{T}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path)
        sim[f"CIFAR100-{T}"] = table["Average"]
        doc += [f"### CIFAR100-{T}\n", markdown(table), ""]
    table = pd.DataFrame(sim)
    table.to_csv(OUT / "vision" / "similarity" / "average.csv")
    doc += ["### 平均の列\n", markdown(table), ""]

    doc.append("## 4. 配備先のタスク数 M（CIFAR-100-20、全パラ。図 4）\n")
    table = vision_table(VISION / "ablation_num_tasks" / "full" / "CIFAR100-20" / "taskseq_A",
                         NUM_TASKS, "target_data_config_split20")
    table = table.drop(columns=["Average"]).rename(columns=lambda c: f"M = {c.split('-task')[0]}")
    path = OUT / "vision" / "num_tasks" / "CIFAR100-20.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path)
    doc += ["各 M は 3 環境（`target_data_config_split20.json`、target 201〜218）の平均。", "",
            markdown(table), ""]

    doc.append("## 5. α（CIFAR-100、ICPR 版の結果。図 3）\n")
    table = alpha_table()
    path = OUT / "vision" / "alpha_icpr" / "first_last_task.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    doc += ["ICPR 版（QuickGELU、λ = 1.0、選好はタスク i の重み ∝ α^i）の再掲。全タスクを学習した後にマージしたモデルの、"
            "最初のタスクと最後のタスクの精度。", ""]
    for T in (5, 20, 50):
        part = table[table["T"] == T]
        wide = part.pivot(index="method", columns="task_order", values=["first_task", "last_task"])
        wide.columns = [f"{'最初' if a == 'first_task' else '最後'}のタスク（順序 {b}）" for a, b in wide.columns]
        wide = wide.reindex(["finetune"] + [f"alpha={a}" for a in ("0.0", "0.3", "0.5", "1.0", "1.5", "2.0")])
        doc += [f"### CIFAR100-{T}\n", "| 手法 | " + " | ".join(wide.columns) + " |",
                "|" + "---|" * (len(wide.columns) + 1)]
        doc += [f"| {m} | " + " | ".join(r) + " |" for m, r in wide.iterrows()]
        doc.append("")

    doc.append("## 6. NLP（LSB、Order 4〜6 をまとめたもの。表 5）\n")
    for (label, name), table in nlp_tables().items():
        table.to_csv(OUT / "nlp" / f"{name}.csv")
        doc += [f"### {label}\n", markdown(table), ""]

    DOC.write_text("\n".join(doc) + "\n")
    print(f"wrote {OUT}/ and {DOC}")


if __name__ == "__main__":
    main()
