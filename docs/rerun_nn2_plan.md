# 再実験の計画（ランダム割り当ての修正と評価の前処理）

ランダム割り当ての修正と評価の前処理の変更を受けて、論文に載せる結果を出し直すための計画である。
学習はやり直さず、既存のチェックポイントからマージと評価だけを行う。

- 作成：2026-12-31
- 状態：計画（未実行）。設定ファイルと NLP の準備スクリプト（§4.1）は未作成
- コード：`fix/masked-magmax-budget` の `da3c514` 以降（両マシンで同じコミットを使う）
- 関連
  - [random_assignment_fix_plan.md](random_assignment_fix_plan.md)：ランダム割り当ての修正
  - [additional_experiments_plan.md](additional_experiments_plan.md)：前回の再実験（C1〜C7、R1〜R4、N1）。資源、準備、起動の方法はこの文書と同じ。決定 D6（評価の前処理はそのまま）はこの計画で置き換える

## 1. やり直す理由と範囲

| 変更 | 影響する結果 |
|---|---|
| ランダム割り当ての修正（`mask_and_merge_by_weights`） | Tunable MAGMAX のすべて（画像・NLP） |
| 評価の前処理を `val_preprocess` に統一（`src/eval.py`） | 画像のターゲットデータの評価すべて（**全手法**）。Cos・MMD・OT の重みも変わる |
| NLP の比率を `["1/3", "1/3", "1/3"]` に（target 11〜15） | NLP の target 11〜15（全手法） |

- **やり直さないもの**
  - 学習：チェックポイントはそのまま使う
  - NLP の Tunable MAGMAX 以外の手法の、target 11〜15 以外の結果
  - NLP の Average Accuracy（全テストセットでの評価）：ターゲット環境によらない
- **要判断**：α の図（図 3。ICPR 版の結果を流用中）。§6 を参照

## 2. 決定事項

| # | 決定 |
|---|---|
| E1 | 両マシンで `fix/masked-magmax-budget` の同じコミットを使う。起動前にコミットしていない変更がないことを確かめる |
| E2 | 前の結果 `logs/results-nn/` を `logs/results-nn-v1/` に名前を変えて残し、新しい結果を `logs/results-nn/` に書く。集計スクリプトと文書のパスは変えずに済む。`alpha_icpr/`（ICPR 版の α）は新しい側にコピーし直す |
| E3 | NLP は、新しいベースのディレクトリ `/mnt/ssd/KeiHiroshima/tunable_magmax_nn2` で行う。NLP の結果はチェックポイントの横に書かれるので、チェックポイントはシンボリックリンクで並べる。やり直さない結果（E3'）だけを前の場所からコピーしておく |
| E3' | コピーするもの：Tunable MAGMAX 以外の手法の、target 11〜15 以外の JSON と、全テストセットの評価の JSON。コピーした環境は飛ばされ、足りない分だけが評価される |
| E4 | 分担は前回と同じ。zeus01 は CIFAR-100、zeus03 は ImageNet-R と NLP |
| E5 | 優先度：主の比較（Label・OT、全手法）→ M の実験 → Cos・MMD。主の表の結果を先にそろえる |

## 3. 実験

共通の設定（前回の §3.1 と同じ。前処理だけが変わる）：ViT-B/16（QuickGELU）、`MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg`、`results_root=logs/results-nn`、タスク順序 A、seed 3〜5、T = 5・20・50、λ = 0.5、`target_config=target_data_config`、変種は `full` と `lora-reuse` で、すべて `merge_only_variants` とする。

手法の略記：基本 = `finetune random_mix average magmax masked_magmax_with_targetdata`、TIES 系 = `ties weighted_ties_with_targetdata`。

### zeus03：NLP と ImageNet-R（GPU 0〜2）

| # | 設定ファイル（作る） | 中身 | ジョブ | GPU 時間 |
|---|---|---|---|---|
| N2 | `scripts/nlp/experiments/rerun_nn2.sh` | `MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_nn2`、`variants="t5-base:full t5-base:lora-reuse t5-large:lora-reuse"`、`finetune=0`、全 7 手法、`orders_LSB="4 5 6"`、seed 3〜5、`target_config=target_data_config_lsb`、`gpu_ids="1 2"` | 27 | 10〜20 |
| R5 | `imagenetr_nn2_main` | 基本、`labels ot_embedded`。段階なし（T=50 の全パラも 3 並列。R1 と同じ） | 18 | 約 43 |
| R6 | `imagenetr_nn2_ties` | TIES 系、`labels ot_embedded`。段階 small（T=20・5、`heavy_jobs='full 20' heavy_workers=2`）と large（T=50、`gpu_ids="0 1 2" heavy_jobs='full 50' heavy_workers=1`） | 18 | 約 28 |
| R7 | `imagenetr_nn2_similarity` | `masked_magmax_with_targetdata`、`cosine_embedded mmd_embedded`。段階なし | 18 | 約 47 |
| R8 | `imagenetr_nn2_similarity_ties` | `weighted_ties_with_targetdata`、`cosine_embedded mmd_embedded`。段階は R6 と同じ | 18 | 約 38 |

### zeus01：CIFAR-100（GPU 0〜2）

| # | 設定ファイル（作る） | 中身 | ジョブ | GPU 時間 |
|---|---|---|---|---|
| C8 | `cifar_nn2_main` | 基本、`labels ot_embedded`。段階なし | 18 | 約 29 |
| C9 | `cifar_nn2_ties` | TIES 系、`labels ot_embedded`。段階は R6 と同じ | 18 | 約 19 |
| C10 | `cifar_nn2_num_tasks` | `variants=full`、`n_splits_list=20`、`target_config=target_data_config_split20`、`magmax masked_magmax_with_targetdata`、`labels ot_embedded cosine_embedded`、`results_prefix=ablation_num_tasks` | 3 | 約 5 |
| C11 | `cifar_nn2_similarity` | R7 と同じ（CIFAR-100） | 18 | 約 25 |
| C12 | `cifar_nn2_similarity_ties` | R8 と同じ（CIFAR-100） | 18 | 約 20 |

- **TIES 系を分ける理由**：全パラの T=50 の TIES は約 216 GB のメモリを使うので、1 つずつしか動かせない（`heavy_jobs`）。基本の手法と Tunable MAGMAX をこれと分けると、T=50 の全パラも 3 並列で動かせる。前回の R4 は、これを分けなかったので、T=50 の段階を GPU 1 枚で 2 日かけて動かした
- **経過時間の見込み**：zeus03 は約 170 GPU 時間で 2.5〜3 日。zeus01 は約 100 GPU 時間で 1.5〜2 日。見積もりの根拠は付録 A
- **調整**：zeus01 が先に終わったら、zeus03 で未着手の ImageNet-R の LoRA reuse のジョブ（R7・R8）を zeus01 に移す。adapter（約 260 MB）とデータ（`imagenet-r`、`imagenet-r_subsets`）をコピーし、seed 単位で分ける

## 4. 手順

### 4.1 実装（zeus03。計画の承認後）

1. §3 の設定ファイル 9 個を `scripts/{vision,nlp}/experiments/` に作る。前回の設定ファイル（`imagenetr_lora_reuse.sh` など）を写し、`merge_fns`・`similarity_metrics`・段階・`log_dir` だけを変える
2. NLP のベースのディレクトリを作るスクリプトを作る（E3・E3'）。チェックポイントと adapter のファイルはリンク、E3' の JSON はコピー
3. `dry_run=1` で、各実験のジョブの一覧を確かめる
4. テストを通してコミットし、push する

### 4.2 準備

```bash
# 両マシン
cd ~/tunable-magmax
git status                       # コミットしていない変更がないこと
git fetch && git switch fix/masked-magmax-budget && git pull && uv sync
mv logs/results-nn logs/results-nn-v1          # E2
# zeus03 だけ：ICPR 版の α を戻す
mkdir -p logs/results-nn/vision/ViT-B-16/sequential_finetuning/class_incremental
cp -a logs/results-nn-v1/vision/ViT-B-16/sequential_finetuning/class_incremental/alpha_icpr \
      logs/results-nn/vision/ViT-B-16/sequential_finetuning/class_incremental/
```

- zeus01：`bash scripts/vision/setup_base_dir.sh zeus01` が `result: ready` を出すこと
- zeus03：NLP のベースのディレクトリを作る（4.1 の 2）。ImageNet-R のサブセットの確認（`uv run python -m src.datasets.prepare_imagenetr --check_variants ""` が `ready`）

### 4.3 試運転（各マシンの最初のジョブで確かめる）

本番の最初の実験（zeus03 は N2 と R5、zeus01 は C8）を起動し、T=5・seed 3 のジョブが終わった時点で確かめる。満たさなければ止めて、`logs/results-nn/` の該当部分を消してから直す。

1. ログにエラーがなく、結果の JSON が 26 環境ぶんある
2. 結果の JSON が意図どおり：`weights_each_task` の合計が 1、`num_unaligned` のタスク 1 と重みが 0 のタスクが 0、`num_params_all` が ViT の全パラで 86,192,640
3. 決定性：1 環境を別の results root で評価し直し、精度と重みが一致する（2026-12-31 の確認と同じ。付録 B）
4. NLP：target 11〜15 の重みが [1/3, 1/3, 1/3]、E3' でコピーした環境が飛ばされている

### 4.4 本番の順番

| マシン | 順番 | コマンド |
|---|---|---|
| zeus03 | N2 → R5 → R6 → R7 → R8 | N2 を `bash scripts/nlp/launch_experiment.sh rerun_nn2` で起動し、終わってから `bash scripts/vision/launch_chain.sh imagenetr_nn2_main imagenetr_nn2_ties imagenetr_nn2_similarity imagenetr_nn2_similarity_ties` |
| zeus01 | C8 → C9 → C10 → C11 → C12 | `bash scripts/vision/launch_chain.sh cifar_nn2_main cifar_nn2_ties cifar_nn2_num_tasks cifar_nn2_similarity cifar_nn2_similarity_ties` |

- N2 は GPU 1・2 だけを使う。GPU 0 で R5 を並行して動かしてもよい（R5 の `gpu_ids` を一時的に `0` にする）
- 終わったら各実験の `<log_dir>/status`（段階のある実験は `status.<段階>`）に `FAILED` がないことを確かめる

### 4.5 結果の回収

前回の §3.7 と同じ。zeus01 の `logs/results-nn/vision/` と `logs/runs/vision/` を zeus03 に `rsync` し、NLP の JSON を `/mnt/ssd/KeiHiroshima/tunable_magmax_nn2/checkpoints/.../LSB*/` から `logs/results-nn/nlp/` にコピーする。その後、集計（[results_nn_summary.md](results_nn_summary.md) の手順）をやり直し、`logs/README.md` の索引を更新する。

## 5. 結果と論文の表の対応

| 論文 | 使う結果 |
|---|---|
| 表 2・3・付録（全パラ） | C8・C9、R5・R6 の `full/` |
| 表 4（LoRA reuse） | C8・C9、R5・R6 の `lora-reuse/` |
| 表 5（NLP） | N2 |
| 表 6（分析。ランダム割り当てを含む） | C8・C9、R5・R6 |
| 表 7（類似度の比較） | C8・R5（Label・OT）と C11・C12・R7・R8（Cos・MMD） |
| 図 4（M） | C10 |
| 図 3（α） | 要判断（§6） |

## 6. 未決事項

1. **α の図（図 3）**：ICPR 版の結果（前の Tunable MAGMAX、学習用の前処理）を流用している。前処理と実装が違うことを注に書いて流用するか、CIFAR-100 の全パラでマージし直すか（α ごとのマージ。マージだけ）
2. **NLP の t5-large の LoRA（タスクごと）**：論文の表 5 にない設定なので、やり直しの範囲に入れていない
3. **見積もりの不確かさ**：C6・C7（CIFAR-100 の Cos・MMD）の実行の記録を受け取っていないので、C11・C12 の時間は ImageNet-R からの推定

## 付録 A. 見積もりの根拠

前回の実行の記録（`logs/runs/{vision,nlp}/<実験>/runner.log`）の、ジョブの開始から終了までの時間の合計（GPU 時間）。

| 前回 | 中身 | GPU 時間 | 今回の対応 |
|---|---|---|---|
| R1 | 学習＋基本（Random Mix・Average なし）、Label・OT | 47.6（学習を約 11 と見て、マージは約 37） | R5 |
| R3 | Random Mix・Average | 6.1 | R5 |
| R2 | TIES 系、Label・OT | 27.7 | R6 |
| R4 | Tunable MAGMAX・Tunable TIES、Cos・MMD | 85.0（R1・R2 の比から、Tunable MAGMAX 約 47、Tunable TIES 約 38 に分けた） | R7・R8 |
| C1 | 学習（全パラ）＋基本、Label・OT | 38.4（学習を約 13 と見て、マージは約 25） | C8 |
| C3 | Random Mix・Average | 3.8 | C8 |
| C2 | TIES 系、Label・OT | 19.0 | C9 |
| C5 | M の実験（MAGMAX、Label・OT） | 3.8（Cos を足して約 5） | C10 |
| C4 | 全パラの Tunable MAGMAX、Cos・MMD | 17.5（LoRA reuse を足して約 25） | C11 |
| — | — | — | C12：C11 の約 0.8 倍と見た |
| tunable_ties（NLP） | t5-base 全パラの Tunable TIES | 1 ジョブ約 9 分 | N2：Tunable MAGMAX は同程度、LoRA reuse と t5-large は数倍と見た |

## 付録 B. 前処理の変更の確認（2026-12-31、zeus03）

- **設定**：ImageNetR-5 の全パラ、seed 3、target 1・6 で、MAGMAX（Label）と Tunable MAGMAX（OT）を 2 回ずつ評価した
- **決定性**：精度、OT の重み、`num_unaligned` が 2 回で完全に一致した
- **前の結果（学習用の前処理）との差**
  - MAGMAX：target 1 が 86.7% → 84.9%、target 6 が 85.0% → 83.8%
  - Tunable MAGMAX（OT）：86.0% → 85.8%、86.1% → 86.3%。ランダム割り当ての修正も含む
  - ImageNet-R の画像は正方形でないものが多い。学習用の前処理は画像のほぼ全体を 224×224 に縮めるのに対し、`val_preprocess` は短い辺を 224 にしてから中央を切り抜くので、端が欠ける。学習も学習用の前処理で行っているので、評価で精度が少し下がるのはこのためとみられる（確かめてはいない）
- **出典**：生データは zeus03 の `/tmp/claude-102268977/s/423205424091/scratchpad/val/run{1,2}/`（一時的な置き場所）、前の結果は `logs/results-nn/vision/ViT-B-16/sequential_finetuning/class_incremental/full/ImageNetR-5/taskseq_A/`（E2 の後は `logs/results-nn-v1/` の下）
