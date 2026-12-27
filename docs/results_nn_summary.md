# 再実験の集計（Neural Networks 版）：生データ・集計のコード・手順

[additional_experiments_plan.md](additional_experiments_plan.md) の実験結果（すべて QuickGELU の CLIP、または T5）を集計した。

- **表**：[results_nn_tables.md](results_nn_tables.md)（`postprocessing/aggregate_results_nn.py` が生成する。手で編集しない）
- **特徴量の距離から選好ベクトルを求める手法（OT・Cos・MMD）の分析**：表は [results_nn_feature_similarity_tables.md](results_nn_feature_similarity_tables.md)（同じスクリプトが生成）、まとめは [results_nn_feature_similarity.md](results_nn_feature_similarity.md)
- 作成：2026-12-12。2026-12-23 に、表記をすべて %・有効数字 3 桁に統一した（ブランチ `results/nn-summary`）

## 1. 生データ

すべて zeus03 の `logs/results-nn/` にある（`logs/` は git の管理外）。

| 結果 | ディレクトリ | 作った実験（実行の記録） |
|---|---|---|
| CIFAR-100、全パラ（9 手法と Tunable MAGMAX の Cos・MMD） | `logs/results-nn/vision/ViT-B-16/sequential_finetuning/class_incremental/full/CIFAR100-{5,20,50}/taskseq_A/<手法>/` | zeus01 の C1〜C4（`logs/runs/vision/cifar_qg_{main,ties,baselines,similarity}/`） |
| CIFAR-100、LoRA reuse（9 手法） | `.../class_incremental/lora-reuse/CIFAR100-{5,20,50}/taskseq_A/<手法>/` | zeus01 の C1〜C3 |
| CIFAR-100-20、配備先のタスク数 M | `.../class_incremental/ablation_num_tasks/full/CIFAR100-20/taskseq_A/<手法>/` | zeus01 の C5（`logs/runs/vision/cifar_qg_num_tasks/`）。Cos は C7（`cifar_qg_num_tasks_cos/`。2026-12-27 に結果を取り込んだ） |
| Cos・MMD（CIFAR-100 の全パラの Tunable TIES と LoRA reuse、ImageNet-R のすべて） | 上と同じ `{full,lora-reuse}/.../<手法>/{cosine_embedded,mmd_embedded}/` | zeus01 の C6（`cifar_qg_similarity_ext/`。2026-12-27 に結果を取り込んだ）、zeus03 の R4（`imagenetr_similarity/`。2026-12-26 完了） |
| ImageNet-R、全パラ・LoRA reuse（9 手法） | `.../class_incremental/{full,lora-reuse}/ImageNetR-{5,20,50}/taskseq_A/<手法>/` | zeus03 の R1〜R3（`logs/runs/vision/imagenetr_{lora_reuse,tunable_ties,baselines}/`） |
| α（ICPR 版の再掲） | `.../class_incremental/alpha_icpr/CIFAR100-{5,20,50}/taskseq_{A,B,C}/acc_*.csv` | ICPR 版（`~/magmax-masked`）からコピー |
| NLP（LSB） | `logs/results-nn/nlp/{t5-base/{LSB,LSB-lora-reuse},t5-large/LSB-lora-reuse}/ft-pattern_<order>-epochs-1-seed:<s>/<手法>/` | t5-base 全パラ：2026-10 の実行。LoRA reuse：2026-11 の実行と N1（`logs/runs/nlp/lora_reuse_baselines/`） |

- 画像の結果は、1 環境・1 seed ごとに 1 つの JSON（`<手法>_lambda0.5_[<類似度>_]target<id>_seed<s>.json`）。使う値は `overall_accuracy`。
- `<手法>` のディレクトリ名：`finetune`、`random_mix`、`average`、`ties`、`magmax`、`masked_magmax_with_targetdata/{labels,ot_embedded,cosine_embedded,mmd_embedded}`、`weighted_ties_with_targetdata/{labels,ot_embedded}`。
- 画像の実行（C1〜C5、R1〜R3）は、どれも起動時の未コミットの変更が 0 件で、`zeroshot.pt`・`zeroshot_unpacked.pt` が QuickGELU（sha256 `958a49bc…`・`c46968df…`）。起動時のコミットは R1 が `215b4dc`、ほかは `056acf5`（差は実験が読まないファイルだけ）。各実験の `run_info.txt` にある。
- 取り込みの記録（zeus01 から zeus03 へ、ICPR 版からのコピー）は [logs/README.md](../logs/README.md)。

## 2. 集計のコード

| ファイル | 役割 |
|---|---|
| `postprocessing/aggregate_results_nn.py` | **入口**。下の 2 つを使って全部の表を作り、CSV と `docs/results_nn_tables.md` を書く。α の集計もここ（`alpha_table`） |
| `postprocessing/plot_num_tasks_nn.py` | 図 4（精度と配備先のタスク数 M）。集計は `aggregate_results_nn.py` の `per_seed` と同じ |
| `postprocessing/icpr_tables_nn.py` | ICPR 版の結果の表（表 2〜8、図 4）を同じ範囲・並びで作り直す。OT がある表に Cos を加える。`aggregate_results_nn.py` の関数を使うので値は同じ。出力は [results_nn_icpr_tables.md](results_nn_icpr_tables.md) と `logs/summaries/results-nn/vision/icpr/*.csv` |
| `postprocessing/nn_tables_cos.py` | NN 版の原稿に載せる表をすべて集める（比較手法の表は Cos と Task。OT は類似度の比較だけ）と、図 4 相当（MAGMAX・Cos・Task）。`aggregate_results_nn.py` の関数を使う。出力は [results_nn_tables_cos.md](results_nn_tables_cos.md) と `logs/summaries/results-nn/nn_cos/` |
| `postprocessing/build_comparison_table.py` | 画像の表の集計（`build_comparison_table` 関数） |
| `postprocessing/aggregate_nlp_logs.py` | NLP の表の集計 |
| `postprocessing/results.py` | 結果の JSON のパスの組み立て（`vision_result_path`）、手法の表示名（`COMPETITOR_ALL_DICT`）、設定ファイルの読み込み |
| `configs/target_data_config.json` | 画像の主な比較のターゲット環境（混合比 5 種類 × 5 variant と、全タスク均等の target 26） |
| `configs/target_data_config_split20.json` | M の実験（M = 1、2、3、5、10、20 × 3 環境。target 201〜218） |
| `configs/target_data_config_lsb.json` | NLP のターゲット環境 |

## 3. 集計の手順

```bash
cd ~/tunable-magmax       # zeus03
uv run python postprocessing/aggregate_results_nn.py
```

これで、次のものが作られる（1 分ほど）。

- `logs/summaries/results-nn/vision/main/{full,lora-reuse}_{CIFAR100,ImageNetR}-{5,20,50}.csv`（12 個）と `average_{full,lora-reuse}.csv`
- `logs/summaries/results-nn/vision/similarity/CIFAR100-{5,20,50}.csv`、`average.csv`
- `logs/summaries/results-nn/vision/similarity/{full,lora-reuse}_{CIFAR100,ImageNetR}_{magmax,ties}.csv`（ICPR 版の表 4 の形。8 個）
- `logs/summaries/results-nn/vision/num_tasks/CIFAR100-20.csv`
- `logs/summaries/results-nn/vision/alpha_icpr/first_last_task.csv`
- `logs/summaries/results-nn/nlp/{t5-base_LSB,t5-base_LSB-lora-reuse,t5-large_LSB-lora-reuse}.csv` と `aggregate_nlp_logs.csv`（全セルの縦長の表）
- `logs/summaries/results-nn/vision/feature_similarity/{average,win_rates,per_ratio_vs_magmax,per_ratio_vs_best,similarity_metrics,target_task_weight,num_tasks}.csv`
- `docs/results_nn_tables.md`、`docs/results_nn_feature_similarity_tables.md`

### 3.1 画像の表（主な比較、類似度、M）

1. 手法ごと・環境ごと・seed ごとに、JSON の `overall_accuracy` を読む。
2. 混合比（設定ファイルの 1 項目）ごとに、その variant（5 つ。M の実験は 3 つ）の値を seed ごとに平均する。
3. 「Average」は、seed ごとに混合比の列を平均したもの。
4. 各列について、3 seed の平均 ± 標準偏差（不偏）を取る。
5. 全タスク均等の環境（target 26。T=50 にはない）は含めない。
6. % に直し、小数 1 桁に丸める（`build_comparison_table` は小数 3 桁で丸めるので、100 倍すると小数 1 桁にちょうどなり、二重には丸めない）。

λ = 0.5、seed は 3 / 4 / 5。

- ICPR 版の表 4 の形の表（行は T、列は MAGMAX または TIES と、その提案手法の Cos・MMD・OT・Task）は、Average の列だけを示す。結果の JSON が 1 つでも欠けている手法（実験が終わっていない、または未実行）は「—」にする。2026-12-27 の集計で、C6・C7・R4 の結果が入り、「—」はなくなった。
- M の表と図には、Cos（C7）の結果がすべてそろってから Cos の行・線が加わる。

### 3.1.1 図 4

```bash
uv run python postprocessing/plot_num_tasks_nn.py
```

- `logs/summaries/results-nn/vision/num_tasks/accuracy_vs_num_tasks_log_scale_cos.{pdf,png}`：MAGMAX、Tunable MAGMAX (Task)、Tunable MAGMAX (Cos)。論文の図 4 はこちら（OT を Cos に置き換えた）。Cos の結果がそろうまでは描かずに、理由を表示する
- `.../accuracy_vs_num_tasks_log_scale_ot.{pdf,png}`：Cos の代わりに OT。参考
- 描いた値は `accuracy_vs_num_tasks_plot_data_{cos,ot}.csv`（平均、標準偏差、seed 数）
- 値は、M ごとに 3 環境を seed ごとに平均し、3 seed で平均したもの（3.1 と同じ）。「Task」は、ラベルから求める選好ベクトル（表でも同じ名前。`results.py` の `COMPETITOR_ALL_DICT` では、古い報告書・notebook のために「Labels」のまま）

### 3.2 α の表

各 `acc_*.csv` の最後の行（全タスクを学習した後にマージしたモデルの、タスクごとの精度）から、最初のタスク（`task_1`）と最後のタスク（`task_T`）の値を取り、3 seed の平均 ± 標準偏差を取る。T・タスク順序・α（と finetune）ごと。

### 3.3 特徴量の距離を使う手法の分析の表

- 差（「OT − MAGMAX」など）は、3.1 の手順で seed ごとに求めた値（丸める前）の差を、3 seed で平均 ± 標準偏差したもの。
- 「既存手法の最良」は、ターゲットのデータを使わない 5 手法のうち、その設定で Average の列の平均が最も高いもの。
- 環境ごとの勝ち数は、target 1〜25 × seed 3〜5 の 75 ケースで、`overall_accuracy` が相手より高かった数。
- 選好ベクトルの質は、Tunable MAGMAX の JSON の `weights_each_task` のうち、`target_dataset_info.task_idx_selected` のタスクの重みの割合を、環境 × seed で平均したもの。

### 3.4 NLP の表

`aggregate_nlp_logs.py --root logs/results-nn/nlp --methods finetune,random_mix,average,ties,magmax,masked_magmax_with_targetdata,weighted_ties_with_targetdata --scopes LSB,LSB-lora-reuse` を呼ぶ。seed ごとに、列（混合比）の target と 3 つの Order を平均してから、3 seed の平均 ± 標準偏差を取る。表は Order 4〜6 をまとめたもの（`order == "all"`）。

## 4. 注意

- 値はすべて精度（%）で、有効数字 3 桁（小数 1 桁。例：0.848 → 84.8）。標準偏差も同じ桁まで示す。表の太字は、表示している値で比べた各列の最大値。
- 評価は学習用の前処理（ランダムな切り抜きを含む）を使うので、同じモデルでも評価のたびにわずかに揺れる（計画書の決定 D6）。
- α の表は ICPR 版の結果（λ = 1.0、ウォームアップは 500 step 固定）で、ほかの表とはコードと設定が違う（計画書の決定 D4）。
- NLP の t5-base 全パラの Rand Mix・Average は 2026-10-11〜12 の実行で、NLP の Average の不具合（タスク数で割っていなかった）の修正（`99b4dc9`、2026-09-17）の後のコードによる。
