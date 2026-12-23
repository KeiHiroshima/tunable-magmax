#!/usr/bin/env python
"""Aggregate every result of the Neural Networks reruns (logs/results-nn/,
docs/additional_experiments_plan.md) into the paper's tables.

    uv run python postprocessing/aggregate_results_nn.py

Reads (all under logs/results-nn/):
    vision/ViT-B-16/sequential_finetuning/class_incremental/
        {full,lora-reuse}/{CIFAR100,ImageNetR}-{5,20,50}/taskseq_A/   main comparison
        {full,lora-reuse}/{CIFAR100,ImageNetR}-{5,20,50}/taskseq_A/   + Cos / MMD (similarity;
                                                                      "—" until a run is all in)
        ablation_num_tasks/full/CIFAR100-20/taskseq_A/                M ablation (+ Cos once in)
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
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_comparison_table import build_comparison_table  # noqa: E402
from results import (  # noqa: E402
    COMPETITOR_ALL_DICT,
    load_overall_accuracy,
    load_target_data_config,
    vision_result_path,
)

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


def display_name(key: str) -> str:
    """A method's name in these tables: COMPETITOR_ALL_DICT's, except that the
    label-based preference vector is called "Task" here (the NN version's
    name; the dict keeps "Labels" for the older reports and notebooks)."""
    return COMPETITOR_ALL_DICT[key].replace("(Labels)", "(Task)")


def vision_table(results_db: Path, competitors: list[str], target_config: str) -> pd.DataFrame:
    configs = load_target_data_config(str(REPO_ROOT / "configs" / f"{target_config}.json"))
    return to_pct(build_comparison_table(
        vision_result_path(str(results_db), LAMBDA),
        {k: display_name(k) for k in competitors},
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


# --- methods whose preference vector comes from feature distances -------------
# Tunable MAGMAX / Tunable TIES with OT, Cos and MMD (Cos and MMD: CIFAR-100
# full first, then every setting with the cifar_qg_similarity_ext and
# imagenetr_similarity runs):
# the preference vector is computed from the distance between the target data
# and each task's training data in feature space, not from labels.

FEATURE_DOC = REPO_ROOT / "docs" / "results_nn_feature_similarity_tables.md"
BASELINES = ["finetune", "random_mix", "average", "ties", "magmax"]
TM = "masked_magmax_with_targetdata"
TT = "weighted_ties_with_targetdata"
METRIC_LABEL = {"labels": "Task", "ot_embedded": "OT", "cosine_embedded": "Cos", "mmd_embedded": "MMD"}


def _ratio_label(config: dict) -> str:
    return f"{config['num_task_to_be_fetched']}-task ({', '.join(str(r) for r in config['ratio_task_to_be_fetched'])})"


def per_seed(results_db: Path, keys: list[str], target_config: str = "target_data_config") -> dict:
    """{key: DataFrame(index=seed, columns=mixing ratios + "Average")} of raw
    accuracies (0-1), aggregated as build_comparison_table does: per seed, the
    mean over a ratio's variants; "Average" the per-seed mean of the ratios."""
    configs = [c for c in load_target_data_config(str(REPO_ROOT / "configs" / f"{target_config}.json"))
               if c["num_task_to_be_fetched"] > 0]
    path_fn = vision_result_path(str(results_db), LAMBDA)
    out = {}
    for key in keys:
        columns = {}
        for config in configs:
            ids = [v["target_id"] for v in config["variants"]]
            long = load_overall_accuracy(path_fn, {key: key}, ids, SEEDS)
            columns[_ratio_label(config)] = long.groupby("seed")["overall_accuracy"].mean()
        frame = pd.DataFrame(columns)
        frame["Average"] = frame.mean(axis=1)
        out[key] = frame
    return out


def per_env(results_db: Path, key: str) -> dict:
    """{(target_id, seed): overall_accuracy} for the main config's targets 1-25."""
    path_fn = vision_result_path(str(results_db), LAMBDA)
    configs = [c for c in load_target_data_config(str(REPO_ROOT / "configs" / "target_data_config.json"))
               if c["num_task_to_be_fetched"] > 0]
    ids = [v["target_id"] for c in configs for v in c["variants"]]
    long = load_overall_accuracy(path_fn, {key: key}, ids, SEEDS)
    return {(int(t), int(s)): a for t, s, a in zip(long["target_id"], long["seed"], long["overall_accuracy"])}


def diff(a: pd.Series, b: pd.Series) -> str:
    """Paired difference in points: mean ± std over seeds of a - b."""
    d = 100 * (a - b)
    return f"{d.mean():+.1f} ± {d.std():.1f}"


VARIANT_LABEL = {"full": "全パラ", "lora-reuse": "LoRA reuse"}
SETTINGS = [(d, v, T) for d in ("CIFAR100", "ImageNetR") for v in ("full", "lora-reuse") for T in (5, 20, 50)]
# Table 4 of the ICPR paper (table 7 of the NN version): the target-agnostic
# merge, then the proposed merge with each preference vector, in the paper's
# column order. One family per merge the preference vector weights.
TABLE4_METRICS = ["cosine_embedded", "mmd_embedded", "ot_embedded", "labels"]
TABLE4_FAMILIES = {"magmax": ("MAGMAX", TM, "T-MAGMAX"), "ties": ("TIES", TT, "T-TIES")}


def has_results(results_db: Path, key: str, target_config: str = "target_data_config") -> bool:
    """Whether every result JSON per_seed would read for `key` is there (an
    experiment still running, or not run yet, leaves some out)."""
    configs = [c for c in load_target_data_config(str(REPO_ROOT / "configs" / f"{target_config}.json"))
               if c["num_task_to_be_fetched"] > 0]
    path_fn = vision_result_path(str(results_db), LAMBDA)
    return all(Path(path_fn(key, v["target_id"], s)).is_file()
               for c in configs for v in c["variants"] for s in SEEDS)


def similarity_table(dataset: str, variant: str, family: str) -> pd.DataFrame:
    """Table 4's shape for one (dataset, variant): rows T = 5/20/50, columns
    the baseline merge and its preference-weighted version with each metric;
    the Average column as mean ± std (%) over seeds; "—" where a method's
    results are not all there yet."""
    base, fn, label = TABLE4_FAMILIES[family]
    keys = {family: base, **{f"{fn}-{m}": f"{label} ({METRIC_LABEL[m]})" for m in TABLE4_METRICS}}
    rows = []
    for T in (5, 20, 50):
        db = VISION / variant / f"{dataset}-{T}" / "taskseq_A"
        row = {"T": T}
        for key, name in keys.items():
            if has_results(db, key):
                avg = per_seed(db, [key])[key]["Average"]
                row[name] = pct(avg.mean(), avg.std())
            else:
                row[name] = "—"
        rows.append(row)
    return pd.DataFrame(rows).set_index("T")


def markdown_partial(table: pd.DataFrame) -> str:
    """markdown() for a table whose cells may be "—" (not run yet): the best
    mean of each row in bold, rows being T here."""
    lines = ["| T | " + " | ".join(table.columns) + " |", "|" + "---|" * (len(table.columns) + 1)]
    for t, row in table.iterrows():
        means = [float(x.split("±")[0]) for x in row if x != "—"]
        cells = []
        for x in row:
            if x != "—" and float(x.split("±")[0]) == max(means):
                m, s = [y.strip() for y in x.split("±")]
                x = f"**{m}** ± {s}"
            cells.append(x)
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def target_task_weight(results_db: Path, metric: str) -> float:
    """Mean over environments and seeds of the preference weight Tunable MAGMAX
    put on the tasks the environment actually draws from (1 = all of it)."""
    shares = []
    for f in (results_db / TM / metric).glob("*.json"):
        d = json.loads(f.read_text())
        if "weights_each_task" not in d or d["target_dataset_info"].get("target_id") == 26:
            continue
        w = d["weights_each_task"]
        shares.append(sum(w[i] for i in d["target_dataset_info"]["task_idx_selected"]) / sum(w))
    return 100 * st.mean(shares)


def feature_similarity_report() -> list[str]:
    out_dir = OUT / "vision" / "feature_similarity"
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = [
        "# 特徴量の距離から選好ベクトルを求める手法の集計（Neural Networks 版）",
        "",
        "`postprocessing/aggregate_results_nn.py` が `logs/results-nn/` から生成した。手で編集しない。"
        "読み方とまとめは [results_nn_feature_similarity.md](results_nn_feature_similarity.md)。",
        "",
        "精度は %（小数 1 桁）。「差」は、seed ごとの差（ポイント）の 3 seed の平均 ± 標準偏差。"
        "「既存手法の最良」は、ターゲットのデータを使わない 5 手法（Baseline、Rand Mix、Average、TIES、MAGMAX）のうち、"
        "その設定で Average の列が最も高いもの。全タスク均等の環境（target 26）は含めない。",
        "",
    ]
    settings, vlabel = SETTINGS, VARIANT_LABEL
    keys = BASELINES + [f"{TM}-labels", f"{TM}-ot_embedded", f"{TT}-ot_embedded"]
    seeds_of = {}
    for d, v, T in settings:
        seeds_of[(d, v, T)] = per_seed(VISION / v / f"{d}-{T}" / "taskseq_A", keys)

    # 1. Average column
    rows = []
    for (d, v, T), r in seeds_of.items():
        best = max(BASELINES, key=lambda k: r[k]["Average"].mean())
        avg = lambda k: f"{100 * r[k]['Average'].mean():.1f}"
        rows.append({
            "設定": f"{d}-{T} {vlabel[v]}",
            "MAGMAX": avg("magmax"),
            "既存手法の最良": f"{avg(best)}（{COMPETITOR_ALL_DICT[best]}）",
            "T-MAGMAX (OT)": avg(f"{TM}-ot_embedded"),
            "T-TIES (OT)": avg(f"{TT}-ot_embedded"),
            "T-MAGMAX (Task)": avg(f"{TM}-labels"),
            "OT − MAGMAX": diff(r[f"{TM}-ot_embedded"]["Average"], r["magmax"]["Average"]),
            "OT − 既存最良": diff(r[f"{TM}-ot_embedded"]["Average"], r[best]["Average"]),
            "T-TIES (OT) − TIES": diff(r[f"{TT}-ot_embedded"]["Average"], r["ties"]["Average"]),
            "OT − Task": diff(r[f"{TM}-ot_embedded"]["Average"], r[f"{TM}-labels"]["Average"]),
        })
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "average.csv", index=False)
    doc += ["## 1. 平均の列（Tunable MAGMAX と Tunable TIES の OT）\n", _plain_markdown(table), ""]

    # 2. win rates per environment
    rows = []
    for d, v, T in settings:
        db = VISION / v / f"{d}-{T}" / "taskseq_A"
        r = seeds_of[(d, v, T)]
        best = max(BASELINES, key=lambda k: r[k]["Average"].mean())
        ot, mg, bb, lab = (per_env(db, k) for k in (f"{TM}-ot_embedded", "magmax", best, f"{TM}-labels"))
        n = len(ot)
        rows.append({
            "設定": f"{d}-{T} {vlabel[v]}",
            "OT > MAGMAX": f"{sum(ot[k] > mg[k] for k in ot)}/{n}",
            "OT > 既存最良": f"{sum(ot[k] > bb[k] for k in ot)}/{n}",
            "OT > Task": f"{sum(ot[k] > lab[k] for k in ot)}/{n}",
        })
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "win_rates.csv", index=False)
    doc += ["## 2. 環境ごとの勝ち数（T-MAGMAX (OT) が相手を上回った、環境 × seed の数）\n", _plain_markdown(table), ""]

    # 3. per mixing ratio
    for sub, name, ref in (("3.1", "MAGMAX", "magmax"), ("3.2", "既存手法の最良", None)):
        rows = []
        for (d, v, T), r in seeds_of.items():
            b = ref or max(BASELINES, key=lambda k: r[k]["Average"].mean())
            ot = r[f"{TM}-ot_embedded"]
            row = {"設定": f"{d}-{T} {vlabel[v]}"}
            row.update({c: diff(ot[c], r[b][c]) for c in ot.columns if c != "Average"})
            rows.append(row)
        table = pd.DataFrame(rows)
        means = {c: f"{st.mean(float(x.split('±')[0]) for x in table[c]):+.1f}" for c in table.columns if c != "設定"}
        table = pd.concat([table, pd.DataFrame([{"設定": "12 設定の平均", **means}])], ignore_index=True)
        table.to_csv(out_dir / f"per_ratio_vs_{'magmax' if ref else 'best'}.csv", index=False)
        doc += [f"## {sub} 混合比ごとの差（T-MAGMAX (OT) − {name}）\n", _plain_markdown(table), ""]

    # 4. Cos and MMD against OT and Task, wherever they have been run
    rows = []
    for d, v, T in settings:
        db = VISION / v / f"{d}-{T}" / "taskseq_A"
        for family, (base, fn, label) in TABLE4_FAMILIES.items():
            keys = [f"{fn}-{m}" for m in METRIC_LABEL]
            if not all(has_results(db, k) for k in keys):
                continue
            r = {**seeds_of[(d, v, T)], **per_seed(db, keys)}
            best = max(BASELINES, key=lambda k: r[k]["Average"].mean())
            row = {"設定": f"{d}-{T} {vlabel[v]}", "手法": label,
                   "元のマージ": f"{100 * r[family]['Average'].mean():.1f}（{base}）",
                   "既存手法の最良": f"{100 * r[best]['Average'].mean():.1f}（{COMPETITOR_ALL_DICT[best]}）"}
            for m, name in METRIC_LABEL.items():
                row[name] = f"{100 * r[f'{fn}-{m}']['Average'].mean():.1f}"
            for m, name in METRIC_LABEL.items():
                row[f"{name} − 元"] = diff(r[f"{fn}-{m}"]["Average"], r[family]["Average"])
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "similarity_metrics.csv", index=False)
    doc += ["## 4. 距離の種類の比較（平均の列。Task・OT・Cos・MMD がすべてそろった設定と手法だけ）\n",
            "「元のマージ」は、選好ベクトルで重み付けする前のマージ（T-MAGMAX なら MAGMAX、T-TIES なら TIES）。"
            "「− 元」はそれとの差。", "", _plain_markdown(table), ""]

    # 5. weight on the target's tasks
    rows = []
    for d, v, T in settings:
        db = VISION / v / f"{d}-{T}" / "taskseq_A"
        row = {"設定": f"{d}-{T} {vlabel[v]}"}
        for m, label in METRIC_LABEL.items():
            row[label] = f"{target_task_weight(db, m):.1f}" if (db / TM / m).is_dir() else "—"
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "target_task_weight.csv", index=False)
    doc += ["## 5. 選好ベクトルの質（ターゲット環境が実際に含むタスクに置かれた重みの割合、%）\n",
            "Tunable MAGMAX の結果の JSON の `weights_each_task` のうち、その環境の `task_idx_selected` のタスクの重みの和を、"
            "重みの総和で割り、環境 × seed で平均した。100 なら、ターゲットにないタスクに重みを置いていない。", "",
            _plain_markdown(table), ""]

    # 6. number of tasks M
    m_db = VISION / "ablation_num_tasks" / "full" / "CIFAR100-20" / "taskseq_A"
    metrics = ["labels", "ot_embedded"] + [m for m in ("cosine_embedded",)
                                           if has_results(m_db, f"{TM}-{m}", "target_data_config_split20")]
    r = per_seed(m_db, ["magmax"] + [f"{TM}-{m}" for m in metrics], "target_data_config_split20")
    cols = [c for c in r["magmax"].columns if c != "Average"]
    pairs = [(m, "magmax") for m in metrics if m != "labels"] + [("labels", "magmax")]
    pairs += [(m, "labels") for m in metrics if m != "labels"]
    key = lambda m: m if m == "magmax" else f"{TM}-{m}"
    name = lambda m: "MAGMAX" if m == "magmax" else METRIC_LABEL[m]
    table = pd.DataFrame([
        {"比較": f"{name(a)} − {name(b)}",
         **{f"M = {c.split('-task')[0]}": diff(r[key(a)][c], r[key(b)][c]) for c in cols}}
        for a, b in pairs
    ])
    table.to_csv(out_dir / "num_tasks.csv", index=False)
    doc += ["## 6. 配備先のタスク数 M（CIFAR-100-20、全パラ、差）\n", _plain_markdown(table), ""]
    return doc


def _plain_markdown(table: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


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

    doc += ["### 全設定（ICPR 版の表 4 の形）\n",
            "行は T、列は既存のマージと、それを選好ベクトルで重み付けした提案手法（Cos・MMD・OT・Task）。"
            "値は平均の列（target 26 を除く全環境の平均）の、seed 3〜5 の平均 ± 標準偏差（%）。"
            "太字は各行の最大値。「—」は結果がまだそろっていないもの。", ""]
    for family, (base, _, label) in TABLE4_FAMILIES.items():
        for dataset in ("CIFAR100", "ImageNetR"):
            for variant, vlabel in VARIANT_LABEL.items():
                table = similarity_table(dataset, variant, family)
                table.to_csv(OUT / "vision" / "similarity" / f"{variant}_{dataset}_{family}.csv")
                doc += [f"#### {dataset}（{vlabel}）：{base} と {label}\n", markdown_partial(table), ""]

    doc.append("## 4. 配備先のタスク数 M（CIFAR-100-20、全パラ。図 4）\n")
    m_db = VISION / "ablation_num_tasks" / "full" / "CIFAR100-20" / "taskseq_A"
    # Cos (cifar_qg_num_tasks_cos) joins once all of its results are in.
    cos = f"{TM}-cosine_embedded"
    table = vision_table(m_db, NUM_TASKS + ([cos] if has_results(m_db, cos, "target_data_config_split20") else []),
                         "target_data_config_split20")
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
    FEATURE_DOC.write_text("\n".join(feature_similarity_report()) + "\n")
    print(f"wrote {OUT}/, {DOC} and {FEATURE_DOC}")


if __name__ == "__main__":
    main()
