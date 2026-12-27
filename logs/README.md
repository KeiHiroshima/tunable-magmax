# logs/ の構成と索引

実験の結果と実行の記録を置くディレクトリ。このファイル以外は `.gitignore` の対象で、リポジトリには入らない。どの実験のデータがどこにあるかは、このファイルで管理する。

## 構成

```
logs/
├── README.md     このファイル（構成のルールと索引）
├── results/      評価結果の JSON。集計スクリプトの入力
│   ├── vision/ViT-B-16/sequential_finetuning/class_incremental/<学習の方式>/<dataset>-<T>/taskseq_<順序>/<merge_fn>/
│   └── nlp/<model>/<設定>/ft-pattern_<order>-epochs-<e>-seed:<s>/<merge_fn>/
├── results-nn/   論文（Neural Networks 版）のための結果。構成は results/ と同じ（docs/additional_experiments_plan.md）
├── runs/         実行の記録（run ごとのログ、run_info.txt、実行時のコードの差分、標準出力）
│   ├── vision/<実験名>/
│   └── nlp/<実験名>/
├── summaries/    集計した CSV
│   └── nlp/
└── legacy/       今の実験では使わない古い結果（構成は results/ と同じ）
```

## ルール

1. **結果は `results/`、実行の記録は `runs/`、集計は `summaries/` に分ける。** 古くて使わない結果は `legacy/` に移す。
2. **`results/` の下は、ツールが書き出すパスをそのまま保つ。**
   - vision：`scripts/vision/merge.sh` が `logs/results/vision/<model>/...` に書く。
   - NLP：結果はチェックポイントの横に書かれるので、`rsync` で `logs/results/nlp/<model>/` にコピーする（[docs/nlp_aggregation.md](../docs/nlp_aggregation.md)）。
3. **vision の結果は、学習の方式のディレクトリに置く。** 方式ごとに、正とする学習を 1 つだけ置く。
   - 学習の方式は `full`（全パラメータ学習）、`lora-merge`（タスクごとに LoRA を付け、学習後に重みへ足し込む。O-LoRA の方式）、`lora-reuse`（1 つの LoRA を全タスクで学習し続ける）。`scripts/vision/merge.sh` と `run_parallel_experiment.sh` は、既定でこの名前に書く。
   - **同じ方式を学習し直す前に、今の結果を `legacy/` に移す。** 同じディレクトリに書くと、ファイル名が同じなので上書きされるか、終わった環境として飛ばされる。
   - 1 つのディレクトリの中の手法は、すべて同じチェックポイントからマージしたものにする。別の学習の結果を混ぜると、手法どうしを比べられなくなる。
   - 試運転は `results_prefix` を付けて、`<results_prefix>/<学習の方式>/` に分ける。
   - `reproducing` は、この規則を決める前（2026-09）の実験の名前で、そのまま残している（下の「残っている課題」）。
4. **実行の記録は `runs/<ドメイン>/<実験名>/` に置く。** 各実験スクリプトの `log_dir` で指定する。
5. **実験を 1 つ足したら、下の索引に 1 行足す。**

## 索引

| 期間 | 実験 | レポート | 結果 | 実行の記録 | 実行したマシン（`run_info.txt` の記録） |
|---|---|---|---|---|---|
| 2026-05 | 元の論文の結果（旧コード） | — | `legacy/vision/.../merging_target_data{,_cameraready,_testrun}/` | — | 不明 |
| 2026-09 | vision の再現実験（全パラメータ学習） | [reproduction_report.md](../docs/reproduction_report.md) | `results/vision/.../reproducing/` | — | 記録なし |
| 2026-10 | vision の LoRA（タスクごと）と Core Space | [vision_lora_report.md](../docs/vision_lora_report.md)、[core_space.md](../docs/core_space.md) | `legacy/vision/.../reproducing-lora/` | `runs/vision/lora_sweep/`、`runs/vision/lora_core_sweep/` | 記録なし |
| 2026-11 | vision の LoRA reuse | [vision_lora_reuse_report.md](../docs/vision_lora_reuse_report.md) | `results/vision/.../{full,lora-merge,lora-reuse}/` | `runs/vision/lora_reuse/` | zeus01 |
| 2026-11 | vision の Tunable TIES | [vision_tunable_ties_report.md](../docs/vision_tunable_ties_report.md) | `results/vision/.../{full,lora-reuse}/` の `ties`、`weighted_ties_with_targetdata` | `runs/vision/tunable_ties/` | zeus01 |
| 2026-10 | NLP の StdCL / LSB（6 手法） | [nlp_results_report.md](../docs/nlp_results_report.md)、[nlp_lsb_report.md](../docs/nlp_lsb_report.md) | `results/nlp/t5-base/{StdCL,LSB}/`、`results/nlp/t5-large/{StdCL-lora,LSB-lora}/` | `runs/nlp/sweep/`、`runs/nlp/stdout/` | 記録なし（t5-base の LoRA だけ別のマシン） |
| 2026-11 | NLP の Tunable TIES（LSB） | [nlp_tunable_ties_report.md](../docs/nlp_tunable_ties_report.md) | `results/nlp/*/LSB*/` の `weighted_ties_with_targetdata`、`results/nlp/*/LSB-lora-reuse/` | `runs/nlp/tunable_ties/` | zeus03 |
| 2025-12〜2026-01 | ImageNet-R の論文の結果（旧コード `~/magmax-masked`、`MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/magmax_offline`） | [imagenetr_plan.md](../docs/imagenetr_plan.md) | `legacy/vision/.../merging_target_data/ImageNetR-{5,20,50}/`（評価結果）、`legacy/vision/.../merging/ImageNetR-{5,20,50}/`（`acc`・`bwt` の CSV と図）。Tunable TIES 以外の全手法を、今の名前で `results/vision/.../full/ImageNetR-{5,20,50}/taskseq_A/` にもコピーした | — | zeus03 |

集計の CSV：

- `summaries/nlp/summary.csv`：2026-10 の NLP の集計
- `summaries/nlp/tunable_ties_lsb.csv`：2026-11 の NLP の Tunable TIES の集計
- `summaries/vision/imagenetr_qg/{full,lora-reuse}_ImageNetR-{5,20,50}.csv`：2026-12-11 に作った ImageNet-R（R1〜R3）の集計の古い版（0〜1 の表記）。`summaries/results-nn/` に置き換わったので使わない
- `summaries/results-nn/`：再実験（`logs/results-nn/`）の全部の集計。`postprocessing/aggregate_results_nn.py` が作る。表は `docs/results_nn_tables.md`、生データ・コード・手順は `docs/results_nn_summary.md`

### 残っている課題

- **`results/vision/.../reproducing/`（2026-09、全パラメータ学習）**：`full/`（2026-11）と同じ方式の、別の学習の結果である。ルール 3 に従えば `legacy/` に移すところだが、`full/` にない random_mix と average の結果がここにしかないので、まだ移していない。`full/` のチェックポイント（zeus01）で random_mix と average をマージすれば、`full/` だけで足りるようになり、`reproducing/` を `legacy/` に移せる。

### このマシン（zeus03）にないデータ

- **t5-base の LSB-lora**（[nlp_lsb_report.md](../docs/nlp_lsb_report.md) の t5-base LoRA）：別のマシンで実行した。結果は `results/nlp/t5-base/LSB-lora/` に入るはずだが、まだコピーしていない。

## logs/results-nn/（論文 Neural Networks 版のための結果。2026-12-09〜）

論文に載せる性能比較を、すべて QuickGELU の CLIP でやり直した結果を置く（[docs/additional_experiments_plan.md](../docs/additional_experiments_plan.md)）。`logs/results/` の結果は、構造（GELU と QuickGELU）が揃っていないものを含むので、論文には使わない。

| ディレクトリ | 中身 | 出どころ |
|---|---|---|
| `vision/.../full/`、`vision/.../lora-reuse/` | CIFAR-100（zeus01）、ImageNet-R（zeus03）の全手法 | ImageNet-R：R1〜R3（2026-12-11 完了。集計は `docs/imagenetr_qg_results.md`）。CIFAR-100：C1〜C4（zeus01）。2026-12-12 に `logs/logs-zeus01.zip` から取り込んだ（下の記録）。Cos・MMD の追加：ImageNet-R は R4（zeus03、2026-12-24〜26）、CIFAR-100 は C6（zeus01。2026-12-27 に取り込んだ） |
| `vision/.../ablation_num_tasks/full/` | M を変えた実験（CIFAR-100-20） | C5（zeus01。2026-12-12 に取り込んだ）。Cos は C7（zeus01。2026-12-27 に取り込んだ） |
| `vision/.../alpha_icpr/` | α の実験（ICPR 版。λ = 1.0、タスク順序 A・B・C） | `~/magmax-masked/logs/.../(merged)merging_masked_magmax/` からコピー（378 ファイル） |
| `nlp/t5-base/LSB/`、`nlp/t5-base/LSB-lora-reuse/`、`nlp/t5-large/LSB-lora-reuse/` | NLP の 3 設定 | `logs/results/nlp/` からコピー（1,683・1,197・1,197 ファイル）。LoRA reuse の Rand Mix・Average は計画書の N1（2026-12-10 完了）の結果をチェックポイントの横からコピー（各 486 ファイル） |

### 2026-12-27 zeus01 の C6・C7 の結果の取り込み

- 元：`logs/results-nn-zeus01.zip`（sha256 `d997c5acd588c0da3c5d275778b186aaa0c7262ab8537e7caf37d65733e2e3f8`）。zeus01 の `logs/results-nn/vision/` 全体（JSON 6,222 件と `__MACOSX/` 1 件）。`unzip -t` で壊れていないことを確かめた。
- 取り込んだのは、zeus03 にない 1,440 件だけ（C6・C7 が新しく作った 19 個のディレクトリ。zeus01 側の数と一致）。残りの 4,782 件は zeus03 にすでにある（C1〜C5 と、C4 の全パラの Tunable MAGMAX の Cos・MMD）ので、展開も比較もしていない。
- 手順：1,440 件だけを一時ディレクトリに展開 → 行き先に同じパスがないこと（0 件）と、`rsync -a -O --ignore-existing --dry-run -i` がすべて新しいファイル（1,440 件）であることを確かめた → `rsync -a -O --ignore-existing` で取り込んだ。
- 確認：取り込みの前後で `results-nn/` の全エントリのパス・サイズ・更新時刻を比べ、増えたのはファイル 1,440 件とディレクトリ 29 個だけ、変わったのは新しいディレクトリを入れた 10 個の親ディレクトリの更新時刻だけだった（既存のファイルは 1 件も変わっていない）。取り込んだ 1,440 件の sha256 が一時ディレクトリのものとすべて一致した。
- 中身：`full/CIFAR100-{5,20,50}/` の Tunable TIES の Cos・MMD、`lora-reuse/CIFAR100-{5,20,50}/` の Tunable MAGMAX・Tunable TIES の Cos・MMD、`ablation_num_tasks/full/CIFAR100-20/` の Tunable MAGMAX の Cos（54）。T=5・20 は 78、T=50 は 75 ファイルずつ（各 seed 26・25）で、すべて `overall_accuracy` が数値だった。
- 実行の記録（zeus01 の `logs/runs/vision/cifar_qg_num_tasks_cos/`、`cifar_qg_similarity_ext/`、`chain_cifar_qg_num_tasks_cos.log`）は、このアーカイブに入っていなかったので、まだ受け取っていない。起動時のコミット・全ジョブの成否はこのマシンでは確かめていない。

### 2026-12-12 zeus01 の CIFAR-100 の結果の取り込み

- 元：`logs/logs-zeus01.zip`（zeus01 の `logs/results-nn/vision/` を固めたもの。同じ中身が `logs-zeus01/results-nn/vision/` と `logs-zeus01/vision/` の 2 か所に入っていた。差分がないことを確かめ、前者を使った）。
- 先：`results-nn/vision/`。5,250 ファイルを追加した。既存のファイルの上書きはなかった（`rsync -n -i` で確認）。取り込んだ全ファイルが元と同じことを確かめた。
- 中身：`full/CIFAR100-{5,20,50}/`（9 手法と Tunable MAGMAX の Cos・MMD）、`lora-reuse/CIFAR100-{5,20,50}/`（9 手法）、`ablation_num_tasks/full/CIFAR100-20/`（MAGMAX、Tunable MAGMAX の Label・OT。各 54）、`trial/{full,lora-reuse}/CIFAR100-5/`（試運転、468）。T=5・20 は 78、T=50 は 75 ファイルずつで、すべてそろっていた。
- 実行の記録（zeus01 の `logs/runs/vision/`）は、同日に `logs/runs-zeus01/vision/` として受け取り、`runs/vision/` に移した（128 ファイル。名前の重なりはなく、移した後も中身が同じことを確かめた）。`cifar_qg_trial/`、`cifar_qg_{main,ties,baselines,num_tasks,similarity}/`、`chain_cifar_qg_main.log`、`base_dir_zeus01.txt`。
  - 6 つの実験とも起動時のコミットは `056acf5`（未コミットの変更 0 件）、`zeroshot.pt`・`zeroshot_unpacked.pt` は QuickGELU（sha256 `958a49bc…`・`c46968df…`。zeus03 と同じ）、全ジョブ成功。
  - 全パラの学習は QuickGELU の `zeroshot.pt` から始まっている（ログの `Starting from the zero-shot model`）。QuickGELU の警告とエラーは 0 件。
  - 期間：試運転 2026-12-10 08:35〜、C1 14:37〜12-11 03:42、C2 〜16:58、C3 〜18:20、C5 〜19:46、C4 〜12-12 01:40。

## 2026-11-25 ImageNet-R の準備の記録

[docs/imagenetr_plan.md](../docs/imagenetr_plan.md) §2 の整備のうち、`logs/` に関わるもの。元のファイルは変えていない。

- **論文の ImageNet-R の結果をコピーした**（元：`~/magmax-masked/logs/ViT-B-16/sequential_finetuning/class_incremental/`）。
  - `merging_target_data/ImageNetR-{5,20,50}/` と `merging/ImageNetR-{5,20,50}/` を、同じ名前で `legacy/vision/.../` に置いた（計 2,752 ファイル。中身が元と同じことを確かめた）。
  - full は、Tunable TIES 以外の全手法で論文の結果を使う（計画書 §1）。そこで、`results/vision/.../full/ImageNetR-{T}/taskseq_A/` にも置いた（2,079 ファイル）。
    - 旧コードの名前を今の名前に変えた：`merge_max_abs` → `magmax`、`merge_max_abs_masked_with_targetdata` → `masked_magmax_with_targetdata`、`merge_rnd_mix` → `random_mix`、`sum` → `average`（`finetune` と `ties` は同じ）。ファイル名の先頭も同じように変えた（例：`sum_lambda0.5_target10_seed3.json` → `average_lambda0.5_target10_seed3.json`）。中身は変えていないので、JSON の `merging_function` は旧い名前（`sum` など）のまま。
    - 旧コードは、ターゲット環境に混ぜるタスクを手法ごとに違う乱数で選んでいた。同じ target id でも、手法によって、また今のコードで評価する Tunable TIES とも、環境が完全には同じでない。結論に影響しないと判断して流用した（2026-11-25）。
    - 旧コードの average も、マージしたベクトルをタスク数で割っている（`~/magmax-masked/src/eval.py`）。今の average と同じ計算である。random_mix は、旧コードでは環境ごとに混合を決めていた。
  - `select_one_task_vector` は、今のコードに同じ手法がないので `legacy/` にだけある。
- **full のチェックポイント**（`logs/` の外）：`/mnt/ssd/KeiHiroshima/tunable_magmax/checkpoints/ViT-B-16/sequential_finetuning/class_incremental/ImageNetR-{5,20,50}/ft-pattern_A-epochs-10-seed:{3,4,5}/finetuned_*.pt` は、`/mnt/ssd/KeiHiroshima/magmax_offline/...` の同じ名前のファイルへのシンボリックリンク（225 個）。`magmax_offline` を消すと使えなくなる。

## 2026-11-24 の整理の記録

`logs/` の直下にあったものを、上の構成へ移した。表は最終的な置き場所を示す（いったん `lora_reuse/<学習の方式>/` に置いてから、階層をなくした）。`reproducing-lora`（2026-10、lora-merge）は、同じ方式の 2026-11 の学習（`lora-merge/`）があるので `legacy/` に移した。ファイルの中身は変えていない。移動前後で、全ファイルのチェックサムが一致することを確かめた（結果の JSON は 16,585 個）。

| 移動前 | 移動後 |
|---|---|
| `ViT-B-16/.../reproducing/` | `results/vision/.../reproducing/` |
| `ViT-B-16/.../reproducing-lora/` | `legacy/vision/.../reproducing-lora/` |
| `ViT-B-16_/.../reproducing/` | `results/vision/.../full/` |
| `ViT-B-16_/.../reproducing-lora/` | `results/vision/.../lora-merge/` |
| `ViT-B-16_/.../reproducing-lora-reuse/` | `results/vision/.../lora-reuse/` |
| `ViT-B-16/.../merging_target_data{,_cameraready,_testrun}/` | `legacy/vision/.../`（同じ名前） |
| `nlp/t5-base/`、`nlp/t5-large/` | `results/nlp/t5-base/`、`results/nlp/t5-large/` |
| `nlp/stdout/` | `runs/nlp/stdout/` |
| `nlp/summary.csv` | `summaries/nlp/summary.csv` |
| `nlp/tunable_ties_lsb_summary.csv` | `summaries/nlp/tunable_ties_lsb.csv` |
| `vision_lora_sweep/` | `runs/vision/lora_sweep/` |
| `vision_lora_core_sweep/` | `runs/vision/lora_core_sweep/` |
| `vision_lora_reuse_experiment/` | `runs/vision/lora_reuse/` |
| `vision_tunable_ties_experiment/` | `runs/vision/tunable_ties/` |
| `nlp_sweep/` | `runs/nlp/sweep/` |
| `nlp_tunable_ties_experiment/` | `runs/nlp/tunable_ties/` |

`...` は `ViT-B-16/sequential_finetuning/class_incremental` を指す。

- **`ViT-B-16_` について**：2026-11 の vision の 2 つの実験（zeus01）は、結果を `reproducing*` に書いた。この名前は 2026-09 の再現実験と同じだが、中身は別の学習の結果である（同じ名前のファイル 1,617 個のすべてで精度が違う）。そこで、このマシン（zeus03）にコピーするときに `ViT-B-16_` として分けてあった。今回、学習の方式の名前（`full`、`lora-merge`、`lora-reuse`）に変えた。今後の実行で同じことが起きないよう、`merge.sh` と `run_parallel_experiment.sh` が既定でこの名前に書くようにした。
- **消したもの**（19 ファイル）：
  - macOS の `.DS_Store`（6 個）
  - 終わった実行の `queue*`（中身は空）、`*.lock`、`runner.pid`
  - 空のディレクトリ `DEFAULT_NAME-lora/` と `finetune_target_data/`
