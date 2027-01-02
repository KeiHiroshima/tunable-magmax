"""Every result table and the fig. 4 equivalent for the Neural Networks
manuscript, with Cos as the label-free preference vector of the main
comparison (the ICPR paper used OT there and Cos only in the ablation; the
NN version swaps them: OT appears only in the similarity-metric ablation).

    uv run python postprocessing/nn_tables_cos.py

Tables (docs/results_nn_tables_cos.md; CSVs in logs/summaries/results-nn/nn_cos/):
1. Vision main comparison, Average column per setting: full and LoRA reuse.
   Baselines, Tunable MAGMAX and Tunable TIES with Cos and Task.
2. NLP main comparison (LSB): t5-base full, t5-base LoRA reuse, t5-large
   LoRA reuse. The NLP preference vector is the target's task composition
   (src/nlp/target_data.py build_target_weights), i.e. Task.
3. Similarity-metric ablation (Cos, MMD, OT, Task) for every vision setting,
   Tunable MAGMAX and Tunable TIES.
4. Number of tasks M in the target (CIFAR-100-20, full): MAGMAX, Cos, Task.
A. Vision main comparison per mixing ratio, all 12 settings (appendix).

Figure: fig. 4 with Cos in place of OT (MAGMAX, Cos, Task), drawn by
plot_num_tasks_nn.plot into logs/summaries/results-nn/nn_cos/.

Figs. 2 and 3 of the manuscript are unchanged and not produced here.
Values: accuracy in %, three significant figures, mean ± std over seeds 3-5,
λ = 0.5; aggregation as in aggregate_results_nn.py, whose helpers this uses.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aggregate_results_nn import (  # noqa: E402
    OUT, REPO_ROOT, TABLE4_FAMILIES, TM, TT, VARIANT_LABEL, VISION, display_name, markdown,
    markdown_partial, nlp_tables, similarity_table, vision_table,
)
from icpr_tables_nn import COLUMNS  # noqa: E402
from plot_num_tasks_nn import FIGURES, RESULTS_DB, plot  # noqa: E402

DOC = REPO_ROOT / "docs" / "results_nn_tables_cos.md"
NN_DIR = OUT / "nn_cos"
DATASETS = ("CIFAR100", "ImageNetR")
TS = (5, 20, 50)

METHODS = {
    "finetune": "Baseline",
    "random_mix": "Random Mix",
    "average": "Average",
    "ties": "TIES-Merging",
    "magmax": "MAGMAX",
    f"{TM}-cosine_embedded": "Tunable MAGMAX (Cos)",
    f"{TM}-labels": "Tunable MAGMAX (Task)",
    f"{TT}-cosine_embedded": "Tunable TIES (Cos)",
    f"{TT}-labels": "Tunable TIES (Task)",
}
NUM_TASKS = {"magmax": "MAGMAX", f"{TM}-cosine_embedded": "Tunable MAGMAX (Cos)",
             f"{TM}-labels": "Tunable MAGMAX (Task)"}
NLP_NAMES = {"Tunable MAGMAX": "Tunable MAGMAX (Task)", "Tunable TIES": "Tunable TIES (Task)"}
RAW = "logs/results-nn/vision/ViT-B-16/sequential_finetuning/class_incremental"


def renamed(table: pd.DataFrame, names: dict) -> pd.DataFrame:
    table = table.rename(index={display_name(k): v for k, v in names.items()})
    return table.loc[list(names.values())]


def main():
    NN_DIR.mkdir(parents=True, exist_ok=True)
    doc = [
        "# Neural Networks 版の結果の表（Cos 版）",
        "",
        "`postprocessing/nn_tables_cos.py` が `logs/results-nn/` から生成した。手で編集しない。"
        "NN 版の原稿に載せる結果の表をすべて集めたもの（配置は別に決める）。",
        "",
        "- 比較手法の表では、ラベルを使わない選好ベクトルとして **Cos** を載せる（ICPR 版の OT と Cos の扱いを逆にした）。"
        "OT は類似度の比較（3 節）にだけ出る。Task はラベル（配備先のタスクの構成）から作る選好ベクトル（ICPR 版の Label）。",
        "- 値はすべて精度（%）。有効数字 3 桁（小数 1 桁）で、標準偏差も同じ桁まで示す。seed 3〜5 の平均 ± 標準偏差、λ = 0.5。"
        "画像の各混合比は 5 環境（variant）の平均、Average は混合比の列の平均（全タスク均等の target 26 は除く）。",
        "- 太字は、1・2・4・付録の表では各列、3 節の表では各行の最大値（表示している値で比べたもの）。",
        "- 図 2・3 は変えないので、ここにはない。図 4 相当（OT を Cos に置き換えたもの）は 4 節。",
        "- 集計の方法の詳細は [results_nn_summary.md](results_nn_summary.md)。",
        "",
        "## 生データ",
        "",
        f"- 画像：`{RAW}/{{full,lora-reuse}}/{{CIFAR100,ImageNetR}}-{{5,20,50}}/taskseq_A/<手法>/[<選好ベクトル>/]`"
        "（選好ベクトルは `cosine_embedded`・`mmd_embedded`・`ot_embedded`・`labels`）",
        f"- M の実験：`{RAW}/ablation_num_tasks/full/CIFAR100-20/taskseq_A/`",
        "- NLP：`logs/results-nn/nlp/{t5-base/LSB,t5-base/LSB-lora-reuse,t5-large/LSB-lora-reuse}/`（Order 4〜6 をまとめる）",
        "",
    ]

    # 1. vision, Average column per setting.
    doc.append("## 1. 画像：比較手法の表（平均）\n")
    doc.append("各設定の Average の列（全環境の平均）。混合比ごとの値は付録 A。\n")
    per_ratio = {}
    for variant, vlabel in VARIANT_LABEL.items():
        cols = {}
        for dataset in DATASETS:
            for T in TS:
                db = VISION / variant / f"{dataset}-{T}" / "taskseq_A"
                table = renamed(vision_table(db, list(METHODS), "target_data_config"), METHODS)
                table = table[list(COLUMNS)].rename(columns=COLUMNS)
                per_ratio[(variant, dataset, T)] = table
                cols[f"{dataset}-{T}"] = table["Average"]
        table = pd.DataFrame(cols)
        table.to_csv(NN_DIR / f"vision_main_average_{variant}.csv")
        doc += [f"### 1.{1 if variant == 'full' else 2} {vlabel}\n", markdown(table), ""]

    # 2. NLP.
    doc.append("## 2. NLP：比較手法の表（LSB）\n")
    doc.append("Order 4〜6 をまとめたもの。NLP の選好ベクトルは配備先のタスクの構成そのもの"
               "（`src/nlp/target_data.py` の `build_target_weights`）なので、提案手法は Task だけ。\n")
    for i, ((label, name), table) in enumerate(nlp_tables().items(), 1):
        table = table.rename(index=NLP_NAMES)
        table.to_csv(NN_DIR / f"nlp_main_{name}.csv")
        doc += [f"### 2.{i} {label}\n", markdown(table), ""]

    # 3. similarity ablation.
    doc.append("## 3. 類似度の比較（画像、全設定）\n")
    doc.append("行は T、列は既存のマージと、それを各選好ベクトル（Cos・MMD・OT・Task）で重み付けした提案手法。"
               "Average の列の値。\n")
    i = 0
    for family, (base, _, label) in TABLE4_FAMILIES.items():
        for dataset in DATASETS:
            for variant, vlabel in VARIANT_LABEL.items():
                i += 1
                table = similarity_table(dataset, variant, family)
                table.to_csv(NN_DIR / f"similarity_{variant}_{dataset}_{family}.csv")
                doc += [f"### 3.{i} {dataset}（{vlabel}）：{base} と {label}\n", markdown_partial(table), ""]

    # 4. number of tasks M, and the figure.
    doc.append("## 4. 配備先のタスク数 M（CIFAR-100-20、全パラ。図 4 相当）\n")
    table = renamed(vision_table(RESULTS_DB, list(NUM_TASKS), "target_data_config_split20"), NUM_TASKS)
    table = table.drop(columns=["Average"]).rename(columns=lambda c: f"M = {c.split('-task')[0]}")
    table.to_csv(NN_DIR / "num_tasks_CIFAR100-20.csv")
    plot("cos", FIGURES["cos"], out_dir=NN_DIR)
    fig = NN_DIR.relative_to(REPO_ROOT)
    doc += ["各 M は 3 環境（`configs/target_data_config_split20.json`、target 201〜218）の平均。混合比は (1/M, …, 1/M)。", "",
            markdown(table), "",
            f"図：`{fig}/accuracy_vs_num_tasks_log_scale_cos.pdf`（PNG も同じ場所。描いた値は "
            f"`{fig}/accuracy_vs_num_tasks_plot_data_cos.csv`）。線は MAGMAX・Tunable MAGMAX (Cos)・Tunable MAGMAX (Task)。"
            "ICPR 版の図 4 の OT を Cos に置き換えたもの。縦軸は表と同じ %（ICPR 版は 0〜1）で、横軸・色・印は ICPR 版と同じ。", ""]

    # A. per mixing ratio.
    doc.append("## 付録 A. 画像：比較手法の表（混合比ごと）\n")
    doc.append("列の並びは ICPR 版の表 2 と同じ（D_tar,1〜5 と Average）。\n")
    for variant, vlabel in VARIANT_LABEL.items():
        for dataset in DATASETS:
            for T in TS:
                table = per_ratio[(variant, dataset, T)]
                table.to_csv(NN_DIR / f"vision_main_{variant}_{dataset}-{T}.csv")
                doc += [f"### {dataset}-{T}（{vlabel}）\n", markdown(table), ""]

    DOC.write_text("\n".join(doc) + "\n")
    print(f"wrote {DOC} and {NN_DIR}/")


if __name__ == "__main__":
    main()
