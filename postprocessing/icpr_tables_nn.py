"""The ICPR 2025 paper's result tables (refs/ICPR2025_hiroshima_v3_fixedtypos.pdf),
rebuilt from the NN-version reruns in logs/results-nn/.

Same scope and layout as the paper (full fine-tuning, Tunable MAGMAX only,
the paper's row and column order), with Tunable MAGMAX (Cos) added wherever
the paper shows OT:

- Tables 2, 3, 5-8: per mixing ratio, one table per CIFAR100-T / ImageNetR-T.
- Table 4: the similarity metrics on CIFAR100-T (already has Cos).
- Fig. 4: the number of tasks M in the target environment, as a table.

Values are % to three significant figures, mean ± std over seeds 3-5, as in
aggregate_results_nn.py (whose helpers this uses). Writes
docs/results_nn_icpr_tables.md and logs/summaries/results-nn/vision/icpr/*.csv.

    uv run python postprocessing/icpr_tables_nn.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aggregate_results_nn import (  # noqa: E402
    OUT, REPO_ROOT, TM, VISION, display_name, markdown, markdown_partial, similarity_table, vision_table,
)

DOC = REPO_ROOT / "docs" / "results_nn_icpr_tables.md"
CSV_DIR = OUT / "vision" / "icpr"

# The paper's rows (Tables 2, 3, 5-8), Cos inserted before OT.
METHODS = {
    "finetune": "Baseline",
    "random_mix": "Random Mix",
    "average": "Average",
    "ties": "TIES-Merging",
    "magmax": "MAGMAX",
    f"{TM}-cosine_embedded": "Tunable MAGMAX (Cos)",
    f"{TM}-ot_embedded": "Tunable MAGMAX (OT)",
    f"{TM}-labels": "Tunable MAGMAX (Task)",
}
# The paper's columns D_tar,1..5: our column name -> the paper's heading.
COLUMNS = {
    "2-task (0.5, 0.5)": "D_tar,1 (0.5, 0.5)",
    "2-task (0.8, 0.2)": "D_tar,2 (0.8, 0.2)",
    "3-task (0.33, 0.33, 0.33)": "D_tar,3 (1/3, 1/3, 1/3)",
    "3-task (0.4, 0.4, 0.2)": "D_tar,4 (0.4, 0.4, 0.2)",
    "3-task (0.6, 0.2, 0.2)": "D_tar,5 (0.6, 0.2, 0.2)",
    "Average": "Average",
}
# Paper table number -> setting, in the paper's order.
MAIN_TABLES = [(2, "CIFAR100", 20), (3, "ImageNetR", 5), (5, "CIFAR100", 5), (6, "CIFAR100", 50),
               (7, "ImageNetR", 20), (8, "ImageNetR", 50)]
NUM_TASKS = {"magmax": "MAGMAX", f"{TM}-cosine_embedded": "Tunable MAGMAX (Cos)",
             f"{TM}-ot_embedded": "Tunable MAGMAX (OT)", f"{TM}-labels": "Tunable MAGMAX (Task)"}


def renamed(table: pd.DataFrame, names: dict) -> pd.DataFrame:
    """vision_table's rows (display_name) as the paper's names, in `names`' order."""
    table = table.rename(index={display_name(k): v for k, v in names.items()})
    return table.loc[list(names.values())]


def main():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    doc = [
        "# ICPR 版の結果の表（Neural Networks 版の再実験の結果から）",
        "",
        "`postprocessing/icpr_tables_nn.py` が `logs/results-nn/` から生成した。手で編集しない。"
        "ICPR 版（`refs/ICPR2025_hiroshima_v3_fixedtypos.pdf`）の結果の表を、同じ範囲・並びで作り直したもの"
        "（全パラ、提案手法は Tunable MAGMAX）。ICPR 版で OT がある表には、Tunable MAGMAX (Cos) を加えた。"
        "ICPR 版の Label は Task と呼ぶ。",
        "",
        "値はすべて精度（%）。有効数字 3 桁（小数 1 桁）で、標準偏差も同じ桁まで示す。seed 3〜5 の平均 ± 標準偏差、λ = 0.5。"
        "各混合比は 5 環境（variant）の平均、Average は混合比の列の平均（target 26 を除く）。"
        "集計の方法と生データの場所は [results_nn_summary.md](results_nn_summary.md)。"
        "ICPR 版は精度を小数 2 桁（0.xx）で示していた。",
        "",
        "生データ：`logs/results-nn/vision/ViT-B-16/sequential_finetuning/class_incremental/full/{CIFAR100,ImageNetR}-{5,20,50}/taskseq_A/`"
        "（表 2・3・5〜8・4）、`.../ablation_num_tasks/full/CIFAR100-20/taskseq_A/`（図 4）。",
        "",
    ]

    doc.append("## 表 2・3・5〜8：混合比ごとの精度（全パラ）\n")
    doc.append("太字は各列の最大値（表示している値で比べたもの）。\n")
    for number, dataset, T in MAIN_TABLES:
        db = VISION / "full" / f"{dataset}-{T}" / "taskseq_A"
        table = renamed(vision_table(db, list(METHODS), "target_data_config"), METHODS)
        table = table[list(COLUMNS)].rename(columns=COLUMNS)
        table.to_csv(CSV_DIR / f"table{number}_{dataset}-{T}.csv")
        doc += [f"### 表 {number}：{dataset}-{T}\n", markdown(table), ""]

    doc.append("## 表 4：類似度の比較（CIFAR-100-T、全パラ）\n")
    table = similarity_table("CIFAR100", "full", "magmax")
    table.columns = ["MAGMAX"] + [c.replace("T-MAGMAX", "Tunable MAGMAX") for c in table.columns[1:]]
    table.to_csv(CSV_DIR / "table4_CIFAR100.csv")
    doc += ["Average の列（全環境の平均）。太字は各行の最大値。", "", markdown_partial(table), ""]

    doc.append("## 図 4：配備先のタスク数 M（CIFAR-100-20、全パラ）\n")
    db = VISION / "ablation_num_tasks" / "full" / "CIFAR100-20" / "taskseq_A"
    table = renamed(vision_table(db, list(NUM_TASKS), "target_data_config_split20"), NUM_TASKS)
    table = table.drop(columns=["Average"]).rename(columns=lambda c: f"M = {c.split('-task')[0]}")
    table.to_csv(CSV_DIR / "fig4_CIFAR100-20.csv")
    doc += ["各 M は 3 環境（`target_data_config_split20.json`、target 201〜218）の平均。混合比は (1/M, …, 1/M)。"
            "太字は各列の最大値。図は `postprocessing/plot_num_tasks_nn.py`"
            "（`logs/summaries/results-nn/vision/num_tasks/accuracy_vs_num_tasks_log_scale_{ot,cos}.pdf`）。", "",
            markdown(table), ""]

    doc += ["## ICPR 版にあって、ここにないもの\n",
            "- 表 1（実験の設定）：結果ではない。",
            "- 図 3（α）：OT がなく、再実験もしていない。ICPR 版の結果は "
            "[results_nn_tables.md](results_nn_tables.md) の 5 節に再掲してある。", ""]

    DOC.write_text("\n".join(doc) + "\n")
    print(f"wrote {DOC} and {CSV_DIR}/")


if __name__ == "__main__":
    main()
