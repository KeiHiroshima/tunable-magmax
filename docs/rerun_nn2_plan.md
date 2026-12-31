# 再実験の計画（ランダム割り当ての修正）

ランダム割り当ての修正（[random_assignment_fix_plan.md](random_assignment_fix_plan.md)）を受けて、論文に載せる結果を出し直すための計画である。
評価の前処理の変更（`val_preprocess` への統一）は別のブランチに分け、まず**評価の前処理を変えない状態**で、修正だけの影響を出す。
学習はやり直さず、既存のチェックポイントからマージと評価だけを行う。

- 作成：2026-12-31（同日に、前処理を分ける方針で全面改訂）
- 状態：計画（未実行）。ブランチの整理（§2）、設定ファイル、NLP の準備スクリプト（§5.1）は未着手
- 関連：[additional_experiments_plan.md](additional_experiments_plan.md)（前回の再実験 C1〜C7、R1〜R4、N1。資源、準備、起動の方法はこの文書と同じ）

## 1. 方針

| # | 決定 |
|---|---|
| P1 | 評価の前処理の変更（`da3c514`）を `fix/masked-magmax-budget` から外し、別のブランチ `fix/eval-val-preprocess` に分ける。再実験は前処理を変えない状態（学習用の前処理）で行う |
| P2 | 画像の主の比較で使う類似度は、Label と **Cos**（`cosine_embedded`）とする。OT と MMD は類似度の比較（表 7）だけに使う |
| P3 | 両マシンとも GPU 0〜2 の 3 枚を使う |
| P4 | α の図（図 3）は ICPR 版の結果のままとする |
| P5 | 変わらない結果は前回のものを使う。前回の結果を `logs/results-nn-v1/` に名前を変えて残し、Tunable MAGMAX 以外を `logs/results-nn/` にコピーしてから、Tunable MAGMAX だけを実行する。集計スクリプトと文書のパスは変えずに済む |

## 2. 前処理の変更を分けることの実現可能性

**可能である。** 前処理の変更は 1 コミット（`da3c514`：`src/eval.py` の 1 行とコメント、テストの 1 行）だけで、ほかの修正と独立している。

- **やり方**
  1. `fix/masked-magmax-budget` で `git revert da3c514` を行う。履歴を書き換えないので、push 済みのブランチでも安全
  2. その上に `fix/eval-val-preprocess` を作り、`da3c514` を `cherry-pick` する。このブランチは「ランダム割り当ての修正 + 前処理の変更」になる
- **前処理を戻したときに変わらない結果**：Tunable MAGMAX 以外の手法（Baseline、Random Mix、Average、TIES、MAGMAX、Tunable TIES）は、実装もターゲットデータの読み方も前回と同じなので、前回の結果をそのまま使える。前回の結果はすべての設定・類似度で揃っている（2026-12-31 に件数を確認。T=5・20 は 78 件、T=50 は 75 件）
- **注意**：学習用の前処理では評価に乱数が入る。同じマージを評価し直しても、1 環境あたり平均 0.19〜0.58 ポイント、最大 1.44 ポイント違う（[random_assignment_fix_plan.md](random_assignment_fix_plan.md) §7）。修正前後の比較は、26 環境 × 3 seed の平均で行う
- **前処理の影響の切り分け**：§4 の Q1 で、同じマージを両方の前処理で評価して差を測る。前処理を変えるかどうかは、Q1 の結果を見て決める

## 3. 再実験の範囲

| 変更 | 影響する結果 | やり直すもの |
|---|---|---|
| ランダム割り当ての修正 | Tunable MAGMAX のすべて（画像・NLP） | 画像：Tunable MAGMAX の全設定 × 4 つの類似度。NLP：Tunable MAGMAX の全環境 |
| NLP の比率を `["1/3", "1/3", "1/3"]` に（target 11〜15） | NLP の target 11〜15 の全手法 | NLP：Tunable MAGMAX 以外の 6 手法の target 11〜15 |

- **やり直さないもの**
  - 学習：チェックポイントはそのまま使う
  - 画像の Tunable MAGMAX 以外の手法：前回の結果を使う（§2）
  - NLP の Tunable MAGMAX 以外の手法の、target 11〜15 以外の結果と、Average Accuracy（全テストセットでの評価）
  - α の図（P4）

## 4. 実験

画像の共通の設定（前回の §3.1 と同じ）：ViT-B/16（QuickGELU）、`MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg`、`MAGMAX_DATA_DIR=/mnt/ssd/KeiHiroshima/data`、`results_root=logs/results-nn`、タスク順序 A、seed 3・4・5、λ = 0.5、ターゲットデータ数は T = 5 / 20 / 50 で 1000 / 500 / 200、タスクごとの学習データは 500 件、`gpu_ids="0 1 2"`、`first_core=0`、`cores_per_worker=8`。学習済みのチェックポイントを使うので、どの実験も `merge_only_variants` を `variants` と同じにする。

ジョブは（変種、T、seed）の組で、1 ジョブが下の手法と類似度をすべて順に実行する。

### 4.1 本番（`fix/masked-magmax-budget`、学習用の前処理）

| # | マシン | 設定ファイル（作る） | 対象 | 手法と類似度 | ジョブ | GPU 時間 | 結果 |
|---|---|---|---|---|---|---|---|
| N2 | zeus03 | `scripts/nlp/experiments/rerun_nn2.sh` | NLP の LSB（Order 4・5・6、seed 3・4・5）。t5-base の全パラ、t5-base の LoRA reuse、t5-large の LoRA reuse。学習はしない（`finetune=0`）。`MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_nn2`（§5.1）、`target_config=target_data_config_lsb`、`epochs=1` | Tunable MAGMAX（全 26 環境）。Baseline、Random Mix、Average、TIES、MAGMAX、Tunable TIES（target 11〜15 だけ。ほかの環境はコピー済みの結果で飛ばされる） | 27 | 10〜20（推定） | チェックポイントの横（§5.5 でコピー） |
| R5 | zeus03 | `imagenetr_nn2_main` | ImageNet-R、全パラと LoRA reuse、T = 50・20・5 | Tunable MAGMAX、Label と Cos | 18 | 約 27 | `full/`、`lora-reuse/` |
| R6 | zeus03 | `imagenetr_nn2_similarity` | R5 と同じ | Tunable MAGMAX、OT と MMD | 18 | 約 49 | 同上 |
| C8 | zeus01 | `cifar_nn2_main` | CIFAR-100、全パラと LoRA reuse、T = 50・20・5 | Tunable MAGMAX、Label と Cos | 18 | 約 17 | `full/`、`lora-reuse/` |
| C9 | zeus01 | `cifar_nn2_num_tasks` | CIFAR-100、全パラ、T = 20。`target_config=target_data_config_split20`（M = 1〜20 の 18 環境）、`results_prefix=ablation_num_tasks` | Tunable MAGMAX、Label と Cos | 3 | 約 2 | `ablation_num_tasks/full/` |
| C10 | zeus01 | `cifar_nn2_similarity` | C8 と同じ | Tunable MAGMAX、OT と MMD | 18 | 約 30 | `full/`、`lora-reuse/` |

- **段階を分けない**：Tunable MAGMAX は、全パラの T=50 でも 3 並列で動く（前回の R1・C1 で確認済み）。メモリを多く使う TIES 系は今回は実行しない
- **経過時間の見込み**：zeus03 は約 90 GPU 時間で約 1.5 日、zeus01 は約 50 GPU 時間で約 1 日。見積もりの根拠は付録 A
- **調整**：zeus01 が先に終わったら、zeus03 で未着手の R6 の LoRA reuse のジョブを zeus01 に移す。adapter（約 260 MB）とデータ（`imagenet-r`、`imagenet-r_subsets`、約 2 GB）をコピーし、seed 単位で分ける

### 4.2 前処理の影響の切り分け（`fix/eval-val-preprocess`、`val_preprocess`）

| # | マシン | 対象 | 手法と類似度 | ジョブ | GPU 時間 | 結果 |
|---|---|---|---|---|---|---|
| Q1 | zeus03（ImageNet-R）、zeus01（CIFAR-100） | 全パラ、T = 5、seed 3、全 26 環境。`results_root=logs/results-val-check`（本番の結果と混ぜない） | Baseline、MAGMAX、Tunable MAGMAX（Label と Cos） | 各 1 | 各 1〜2 | `logs/results-val-check/` |

- **比べるもの**：同じ実装のマージを、学習用の前処理（R5・C8 と前回の Baseline・MAGMAX）と `val_preprocess`（Q1）で評価した精度の差。26 環境の平均と、環境ごとの差の分布を見る
- **起動**：R5・C8 の T=5・seed 3 のジョブが終わってから、空いた GPU で実行する。設定ファイルは作らず、`bash scripts/vision/merge_comparison.sh` に環境変数を渡して 1 回だけ実行する
- **前処理を変えることにした場合**：画像のターゲットデータの評価が全手法で変わるので、`fix/eval-val-preprocess` で画像の全手法をやり直す。規模は約 270 GPU 時間（zeus03 約 170、zeus01 約 100）。対象は、CIFAR-100 と ImageNet-R の全パラと LoRA reuse の T = 5・20・50、seed 3〜5 で、全手法（Baseline、Random Mix、Average、TIES、MAGMAX、Tunable MAGMAX と Tunable TIES の 4 つの類似度）と M の実験。NLP は前処理と関係ない

## 5. 手順

### 5.1 実装（zeus03）

1. §2 のブランチの整理（revert と、`fix/eval-val-preprocess` の作成）
2. §4.1 の設定ファイル 6 個を `scripts/{vision,nlp}/experiments/` に作る。前回の設定ファイル（`imagenetr_lora_reuse.sh`、`cifar_qg_num_tasks.sh`、`lora_reuse_baselines.sh` など）を写し、`merge_fns`・`similarity_metrics`・`gpu_ids`・`log_dir` を変える
3. NLP のベースのディレクトリを作るスクリプトを作る。NLP の結果はチェックポイントの横に書かれるので、チェックポイントと adapter はシンボリックリンクで並べる。Tunable MAGMAX 以外の 6 手法について、target 11〜15 以外の結果の JSON と、全テストセットの評価の JSON を前の場所からコピーする
4. `dry_run=1` で各実験のジョブの一覧を確かめ、テストを通してコミットし、push する

### 5.2 準備

```bash
# 両マシン
cd ~/tunable-magmax
git status                       # コミットしていない変更がないこと
git fetch && git switch fix/masked-magmax-budget && git pull && uv sync
mv logs/results-nn logs/results-nn-v1
rsync -a --exclude 'masked_magmax_with_targetdata/' logs/results-nn-v1/ logs/results-nn/   # P5
```

- zeus01：`bash scripts/vision/setup_base_dir.sh zeus01` が `result: ready` を出すこと
- zeus03：NLP のベースのディレクトリを作る（5.1 の 3）。ImageNet-R のサブセットを確かめる（`uv run python -m src.datasets.prepare_imagenetr --check_variants ""` が `ready`）

### 5.3 試運転（各マシンの最初のジョブで確かめる）

N2、R5、C8 を起動し、最初のジョブが終わった時点で確かめる。満たさなければ止め、`logs/results-nn/` のその部分を消してから直す。

1. ログにエラーがなく、Tunable MAGMAX の結果の JSON が環境の数（26 か 25）だけある
2. 結果の JSON の値が意図どおりである
   - `weights_each_task` の合計が 1
   - `num_unaligned` のタスク 1 と、重みが 0 のタスクが 0
   - `num_params_all` が ViT の全パラで 86,192,640
3. NLP：target 11〜15 の重みが [1/3, 1/3, 1/3] で、コピーした環境が飛ばされている

### 5.4 本番の順番

| マシン | 順番 | コマンド |
|---|---|---|
| zeus03 | N2 → R5 → R6（R5 の T=5・seed 3 の後に Q1） | `bash scripts/nlp/launch_experiment.sh rerun_nn2` が終わってから `bash scripts/vision/launch_chain.sh imagenetr_nn2_main imagenetr_nn2_similarity` |
| zeus01 | C8 → C9 → C10（C8 の T=5・seed 3 の後に Q1） | `bash scripts/vision/launch_chain.sh cifar_nn2_main cifar_nn2_num_tasks cifar_nn2_similarity` |

- 終わったら各実験の `<log_dir>/status` に `FAILED` がないことを確かめる

### 5.5 結果の回収

前回の §3.7 と同じ。zeus01 の `logs/results-nn/vision/` と `logs/runs/vision/` を zeus03 に `rsync` する。NLP の JSON は `/mnt/ssd/KeiHiroshima/tunable_magmax_nn2/checkpoints/.../LSB*/` から `logs/results-nn/nlp/` にコピーする。その後、集計（[results_nn_summary.md](results_nn_summary.md) の手順）をやり直し、`logs/README.md` の索引を更新する。

## 6. 結果と論文の表の対応

| 論文 | Tunable MAGMAX | ほかの手法 |
|---|---|---|
| 表 2・3・付録（全パラ。Label と Cos） | R5・C8 の `full/` | 前回（C1〜C4、C6、R1〜R4） |
| 表 4（LoRA reuse。Label と Cos） | R5・C8 の `lora-reuse/` | 前回 |
| 表 5（NLP） | N2 | 前回と N2（target 11〜15） |
| 表 6（分析。ランダム割り当てを含む） | R5・C8 | 前回 |
| 表 7（類似度の比較。Label、Cos、OT、MMD） | R5・R6・C8・C10 | 前回 |
| 図 4（M。MAGMAX、Label、Cos） | C9 | 前回（C5 の MAGMAX） |
| 図 3（α） | ICPR 版（P4） | ICPR 版 |

## 7. 未決事項

1. **前処理を変えるかどうか**：Q1 の結果を見て決める（§4.2）
2. **NLP の t5-large の LoRA（タスクごと）**：論文の表 5 にない設定なので、やり直しの範囲に入れていない
3. **見積もりの不確かさ**：C6・C7（CIFAR-100 の Cos・MMD）の実行の記録を受け取っていないので、C8・C10 の LoRA reuse の時間は推定

## 付録 A. 見積もりの根拠

前回の実行の記録（`logs/runs/vision/<実験>/runner.log`）から求めた、ジョブ 1 つあたりの所要時間の中央値をもとにした。

- **CIFAR-100 の全パラ**
  - Tunable MAGMAX の 1 回のマージ（分）：Label は T = 5 / 20 / 50 で 10 / 16 / 22（[additional_experiments_plan.md](additional_experiments_plan.md) 付録 B）
  - Cos・MMD は、C4（Cos と MMD）のジョブの中央値の半分として 16 / 47 / 108
  - OT は 28 / 62 / 125
- **CIFAR-100 の LoRA reuse**：Label は 7 / 7 / 7、OT は 14 / 33 / 69。Cos・MMD は、全パラの Cos と OT の比を OT に掛けて 8 / 25 / 59
- **ImageNet-R**：前回、zeus03 の ImageNet-R のマージは、CIFAR-100 の見積もりの 1.5〜1.8 倍かかったので、CIFAR-100 の 1.65 倍とした
- **合計**
  - C8：1 seed あたり 332 分 × 3 = 約 17 時間
  - C10：594 分 × 3 = 約 30 時間
  - C9：T=20 の Label と Cos、18 環境で約 2 時間
  - R5：17 × 1.65 = 約 27 時間
  - R6：30 × 1.65 = 約 49 時間
- **N2**：t5-base の全パラの Tunable TIES（全 26 環境）が 1 ジョブ約 9 分だった。Tunable MAGMAX も同程度とみて、LoRA reuse と t5-large は数倍とした（推定）
- **Q1**：CIFAR-100-5 の全パラの Baseline、MAGMAX、Tunable MAGMAX（Label と Cos）は、合わせて約 40 分。ImageNet-R はその 1.65 倍

## 付録 B. 前処理の変更の確認（2026-12-31、zeus03）

- **設定**：ImageNetR-5 の全パラ、seed 3、target 1・6 で、MAGMAX（Label）と Tunable MAGMAX（OT）を `val_preprocess` で 2 回ずつ評価した
- **決定性**：精度、OT の重み、`num_unaligned` が 2 回で完全に一致した
- **前の結果（学習用の前処理）との差**
  - MAGMAX：target 1 が 86.7% → 84.9%、target 6 が 85.0% → 83.8%
  - Tunable MAGMAX（OT）：86.0% → 85.8%、86.1% → 86.3%。ランダム割り当ての修正も含む
  - 2 環境だけで、評価の乱数（1 環境あたり最大 1.44 ポイント）と同じ程度の差なので、まだ結論は出せない。Q1 で確かめる
  - 考えられる理由（確かめていない）
    - ImageNet-R の画像は正方形でないものが多い
    - 学習用の前処理は、画像のほぼ全体を 224×224 に縮める。`val_preprocess` は短い辺を 224 にしてから中央を切り抜くので、端が欠ける
    - 学習は学習用の前処理で行っている
- **出典**
  - 生データ：zeus03 の `/tmp/claude-102268977/s/423205424091/scratchpad/val/run{1,2}/`（一時的な置き場所）
  - 前の結果：`logs/results-nn/vision/ViT-B-16/sequential_finetuning/class_incremental/full/ImageNetR-5/taskseq_A/`（P5 の後は `logs/results-nn-v1/` の下）
