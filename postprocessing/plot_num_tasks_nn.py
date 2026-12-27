#!/usr/bin/env python
"""Plot accuracy against the number of tasks M in the target data
(CIFAR-100-20, full fine-tuning), from the Neural Networks reruns.

    uv run python postprocessing/plot_num_tasks_nn.py

The figure is refs/accuracy_vs_num_tasks_log_scale_v2.pdf redrawn with the
rerun results (zeus01's C5, docs/additional_experiments_plan.md), in two
versions: MAGMAX, Task (the label-based preference vector) and OT; and the
same with Cos in place of OT. Cos comes from
scripts/vision/experiments/cifar_qg_num_tasks_cos.sh; until its results are
in logs/results-nn/, the Cos version is skipped with a message.

Reads:
    logs/results-nn/vision/ViT-B-16/sequential_finetuning/class_incremental/
        ablation_num_tasks/full/CIFAR100-20/taskseq_A/{magmax,masked_magmax_with_targetdata/{labels,ot_embedded,cosine_embedded}}/
    configs/target_data_config_split20.json   (M = 1, 2, 3, 5, 10, 20; 3 targets each, ids 201-218)

Writes (logs/ is not tracked):
    logs/summaries/results-nn/vision/num_tasks/accuracy_vs_num_tasks_log_scale_{ot,cos}.{pdf,png}
    logs/summaries/results-nn/vision/num_tasks/accuracy_vs_num_tasks_plot_data_{ot,cos}.csv

Aggregation is aggregate_results_nn.py's per_seed (the same as table 4 of
docs/results_nn_tables.md): per seed, the mean over an M's three targets;
then the mean over seeds 3-5. The plot shows that mean, as the original did;
the CSV also keeps the std over seeds. Accuracy is in % (the axis and the
CSV), as in the tables; the original figure used 0-1.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from aggregate_results_nn import OUT, VISION, has_results, per_seed  # noqa: E402

RESULTS_DB = VISION / "ablation_num_tasks" / "full" / "CIFAR100-20" / "taskseq_A"
TM = "masked_magmax_with_targetdata"
# Labels, markers and colors as in the original figure (seaborn "deep"'s
# brown, pink and olive, written out so seaborn is not needed). The
# label-based preference vector is shown as "Task". Cos takes OT's place,
# marker and color in its version of the figure.
BASE = {
    "magmax": ("MAGMAX", "o", "#937860"),
    f"{TM}-labels": ("Tunable MAGMAX (Task)", "s", "#da8bc3"),
}
FIGURES = {
    "ot": {**BASE, f"{TM}-ot_embedded": ("Tunable MAGMAX (OT)", "^", "#ccb974")},
    "cos": {**BASE, f"{TM}-cosine_embedded": ("Tunable MAGMAX (Cos)", "^", "#ccb974")},
}


def main():
    for name, methods in FIGURES.items():
        missing = [k for k in methods if not has_results(RESULTS_DB, k, "target_data_config_split20")]
        if missing:
            print(f"skip {name}: results not all in for {missing} under {RESULTS_DB}")
            continue
        plot(name, methods)


def plot(name: str, methods: dict, out_dir: Path | None = None):
    """Draw one version of the figure into out_dir (default: OUT/vision/num_tasks)."""
    r = per_seed(RESULTS_DB, list(methods), "target_data_config_split20")
    rows = []
    for key, (label, _, _) in methods.items():
        frame = r[key].drop(columns=["Average"])
        for col in frame.columns:
            rows.append({
                "method": label,
                "M": int(col.split("-task")[0]),
                # In %, as in the tables (docs/results_nn_tables*.md).
                "mean": 100 * frame[col].mean(),
                "std": 100 * frame[col].std(),
                "n_seeds": frame[col].count(),
            })
    data = pd.DataFrame(rows)
    out_dir = out_dir or OUT / "vision" / "num_tasks"
    out_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(out_dir / f"accuracy_vs_num_tasks_plot_data_{name}.csv", index=False)
    print(data.pivot(index="method", columns="M", values="mean").round(1))

    # utils.setup_plot_style without seaborn: fivethirtyeight + a white grid.
    plt.style.use("fivethirtyeight")
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
                         "grid.color": "#cccccc", "axes.edgecolor": "black"})
    fontsize = 24
    fig, ax = plt.subplots(1, 1, figsize=(9.5, 6))
    for key, (label, marker, color) in methods.items():
        part = data[data["method"] == label].sort_values("M")
        ax.plot(part["M"], part["mean"], lw=3, marker=marker, markersize=14,
                label=label, color=color)
    ax.set_xscale("log")
    ax.set_xlabel(r"Number of Tasks in $\mathcal{D}_{\mathrm{tar}}$", fontsize=fontsize * 1.2)
    ax.set_ylabel("Accuracy (%)", fontsize=fontsize * 1.2)
    ax.tick_params(axis="both", labelsize=fontsize * 0.95)
    ax.legend(fontsize=fontsize * 0.95, loc="best", facecolor="white", framealpha=0.8)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2)
        spine.set_edgecolor("black")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        path = out_dir / f"accuracy_vs_num_tasks_log_scale_{name}.{ext}"
        fig.savefig(path, bbox_inches="tight")
        print("wrote", path)
    plt.close(fig)


if __name__ == "__main__":
    main()
