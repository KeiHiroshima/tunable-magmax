# 再実験の計画（ランダム割り当ての修正）

- 作成：2026-12-31
- 状態：zeus03 の準備は完了。zeus01 の準備と本番は未実行（§5.4）
- コード：`fix/masked-magmax-budget`（両マシンで同じコミット）

## 1. 背景

- **ランダム割り当ての修正**：Tunable MAGMAX（`mask_and_merge_by_weights`）の最後のランダムな割り当てを減らした（[random_assignment_fix_plan.md](random_assignment_fix_plan.md)）。Tunable MAGMAX の結果は、画像・NLP ともすべて変わる。
- **NLP の比率**：LSB の target 11〜15 の比率を `[0.33, 0.33, 0.33]` から `["1/3", "1/3", "1/3"]` に直した。この 5 環境は、評価の標本が変わるので全手法の結果が変わる。
- **評価の前処理**：画像のターゲットデータは、ICPR 版から学習用の前処理（ランダムな切り抜き）で読んでおり、評価に乱数が入る。`val_preprocess` に変えると決定的になる。ただし、2 環境の確認では精度が 1〜2 ポイント下がった（付録 B）。原因を切り分けるため、この変更は別のブランチ `fix/eval-val-preprocess` に分けた。

## 2. 方針

| # | 決定 |
|---|---|
| P1 | 本番は、評価の前処理を変えない状態で行う。前処理の影響は Q1（§3.2）で別に測り、変えるかどうかはその結果で決める |
| P2 | 画像の主の比較は Label と Cos を使う。OT と MMD は類似度の比較（表 7）だけに使う |
| P3 | 学習はやり直さない。マージと評価だけを行う |
| P4 | 変わらない結果は前回のものを使う。画像では Tunable MAGMAX 以外の全手法、NLP では Tunable MAGMAX 以外の手法の target 11〜15 以外 |
| P5 | 前回の結果は `logs/results-nn-v1/` に名前を変えて残す。新しい `logs/results-nn/` には、まず P4 の結果をコピーし、そこに本番の結果を足す。集計スクリプトと文書のパスは変えない |
| P6 | 両マシンとも GPU 0〜2 を使う。CPU は 1 ジョブ 6 コア（コア 6〜23。0〜5 は他の利用者に空ける）。α の図（図 3）は ICPR 版の結果のままとする |

## 3. 実験

画像の設定は前回（[additional_experiments_plan.md](additional_experiments_plan.md) §3.1）と同じである。ViT-B/16（QuickGELU）、タスク順序 A、seed 3・4・5、λ = 0.5 で、ターゲット環境は `configs/target_data_config.json`（T = 5・20 は 26 環境、T = 50 は 25 環境）を使う。
1 ジョブは（変種、T、seed）の 1 組で、表の手法と類似度を順に実行する。

### 3.1 本番（`fix/masked-magmax-budget`）

| # | マシン | 対象 | 手法と類似度 | ジョブ | GPU 時間 |
|---|---|---|---|---|---|
| N2 | zeus03 | NLP の LSB。t5-base の全パラ、t5-base の LoRA reuse、t5-large の LoRA reuse × Order 4・5・6 × seed 3・4・5 | Tunable MAGMAX は全 26 環境。Baseline、Random Mix、Average、TIES、MAGMAX、Tunable TIES は target 11〜15 だけ（ほかの環境はコピーした結果で飛ばされる） | 27 | 10〜20 |
| R5 | zeus03 | ImageNet-R の全パラと LoRA reuse × T = 5・20・50 × seed 3・4・5 | Tunable MAGMAX（Label、Cos） | 18 | 約 27 |
| R6 | zeus03 | R5 と同じ | Tunable MAGMAX（OT、MMD） | 18 | 約 49 |
| C8 | zeus01 | CIFAR-100 の全パラと LoRA reuse × T = 5・20・50 × seed 3・4・5 | Tunable MAGMAX（Label、Cos） | 18 | 約 17 |
| C9 | zeus01 | CIFAR-100 の全パラ、T = 20 × seed 3・4・5。M = 1〜20 の 18 環境（`target_data_config_split20`） | Tunable MAGMAX（Label、Cos） | 3 | 約 2 |
| C10 | zeus01 | C8 と同じ | Tunable MAGMAX（OT、MMD） | 18 | 約 30 |

- 経過時間の見込みは、zeus03 が約 1.5 日（約 90 GPU 時間）、zeus01 が約 1 日（約 50 GPU 時間）。根拠は付録 A。
- **メモリ**：1 ジョブの最大の使用量は次のとおり。N2 は t5-base の全パラを 1 つずつ動かし、LoRA reuse を 3 並列で動かす（2 段階）。
  - 画像の Tunable MAGMAX：ImageNetR-50 の全パラのマージで 31 GB（2027-01-02 に測定）。3 並列で約 100 GB
  - NLP の t5-base の全パラ：TIES 系で 128 GB（前回の tunable_ties の記録）
  - NLP の LoRA reuse：最大 76 GB（同上。t5-large）
- zeus01 が先に終わったら、R6 の LoRA reuse の未着手分を zeus01 に移す。adapter は約 260 MB、データは約 2 GB。

### 3.2 前処理の影響の切り分け（`fix/eval-val-preprocess`）

| # | マシン | 対象 | 手法と類似度 | GPU 時間 |
|---|---|---|---|---|
| Q1 | zeus03（ImageNet-R）、zeus01（CIFAR-100） | 全パラ、T = 5、seed 3、26 環境 | Baseline、MAGMAX、Tunable MAGMAX（Label、Cos） | 各 1〜2 |

- **比べ方**：同じマージを、学習用の前処理（R5・C8 と前回の結果）と `val_preprocess`（Q1）で評価して、精度を比べる。26 環境の平均と、環境ごとの差を見る。
- **前処理を変えることにした場合**：画像の全手法をやり直す（約 270 GPU 時間。範囲は前回の C1〜C7・R1〜R4 と同じ）。NLP は関係しない。

### 3.3 論文の表との対応

| 論文 | Tunable MAGMAX | ほかの手法 |
|---|---|---|
| 表 2・3・付録（全パラ）、表 4（LoRA reuse） | R5・C8 | 前回 |
| 表 5（NLP） | N2 | 前回と N2（target 11〜15） |
| 表 6（分析。ランダム割り当てを含む） | R5・C8 | 前回 |
| 表 7（類似度の比較） | R5・R6・C8・C10 | 前回 |
| 図 4（M） | C9 | 前回（C5 の MAGMAX） |
| 図 3（α） | ICPR 版 | ICPR 版 |

## 4. 起動と回収

| マシン | 順番 | コマンド |
|---|---|---|
| zeus03 | N2 → R5 → R6 | `bash scripts/nlp/launch_experiment.sh rerun_nn2` の後、`bash scripts/vision/launch_chain.sh imagenetr_nn2_main imagenetr_nn2_similarity` |
| zeus01 | C8 → C9 → C10 | `bash scripts/vision/launch_chain.sh cifar_nn2_main cifar_nn2_num_tasks cifar_nn2_similarity` |

- **試運転**：各マシンの最初のジョブが終わった時点で、次の 3 点を確かめる。満たさなければ止める。
  1. 結果の JSON が環境の数だけある
  2. `weights_each_task` の合計が 1 で、`num_unaligned` はタスク 1 と重みが 0 のタスクで 0
  3. NLP の target 11〜15 の重みが [1/3, 1/3, 1/3]
- **Q1**：R5・C8 の T = 5・seed 3 が終わってから、空いた GPU で実行する。実行するのは `fix/eval-val-preprocess` の worktree で、結果は `logs/results-val-check/` に分ける（§5.3）。
- **回収**：前回（§3.7）と同じ。zeus01 の `logs/results-nn/vision/` と `logs/runs/vision/` を zeus03 に `rsync` する。NLP の結果は、`/mnt/ssd/KeiHiroshima/tunable_magmax_nn2/` のチェックポイントの横から `logs/results-nn/nlp/` にコピーする。その後、集計をやり直す（[results_nn_summary.md](results_nn_summary.md)）。

## 5. 準備

### 5.1 両マシン

```bash
cd ~/tunable-magmax
git status                                    # コミットしていない変更がないこと
git fetch && git switch fix/masked-magmax-budget && git pull && uv sync
mv logs/results-nn logs/results-nn-v1          # P5
rsync -a --exclude 'masked_magmax_with_targetdata/' logs/results-nn-v1/ logs/results-nn/
```

zeus01 では、さらに `bash scripts/vision/setup_base_dir.sh zeus01` を実行し、最後の行が `result: ready` になることを確かめる。

### 5.2 zeus03 の NLP

NLP の結果はチェックポイントの横に書かれる。前回の結果を残すため、新しいベースのディレクトリを作る。チェックポイントはリンクで置き、P4 の結果をコピーする。

```bash
bash scripts/nlp/setup_rerun_base_dir.sh      # /mnt/ssd/KeiHiroshima/tunable_magmax_nn2 を作る
```

### 5.3 Q1 の worktree

```bash
git worktree add ../tunable-magmax-val fix/eval-val-preprocess
cd ../tunable-magmax-val && uv sync
```

Q1 は worktree で、1 組（全パラ、T = 5、seed 3）だけ実行する。zeus01 では `dataset=CIFAR100` にする。

```bash
cd ../tunable-magmax-val
MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg MAGMAX_DATA_DIR=/mnt/ssd/KeiHiroshima/data \
results_root=logs/results-val-check dataset=ImageNetR n_splits=5 seed=3 gpu_id=0 \
merge_fns="finetune magmax masked_magmax_with_targetdata" similarity_metrics="labels cosine_embedded" \
bash scripts/vision/merge_comparison.sh
```

### 5.4 準備の状況

| 項目 | zeus03 | zeus01 |
|---|---|---|
| ブランチ（`fix/masked-magmax-budget`）と `uv sync` | 済み（2026-12-31） | 未 |
| `logs/results-nn-v1/` への移動とコピー（§5.1） | 済み。JSON 18,213 件のうち、Tunable MAGMAX 以外の 13,445 件をコピーした。NLP の target 11〜15 のコピー（810 件）は、古い結果が残らないように消した | 未 |
| ImageNet-R のデータとチェックポイント | 済み（`ready`、全パラと LoRA reuse の T = 5・20・50 × seed 3〜5） | — |
| `setup_base_dir.sh zeus01` | — | 未 |
| NLP のベースのディレクトリ（§5.2） | 済み。各設定でリンク 135 個、コピーした結果 1,179 件（9 run × 131） | — |
| Q1 の worktree（§5.3） | 済み | 未 |
| `dry_run` | 済み（R5・R6・C8〜C10 は各 18 ジョブ（C9 は 3）、N2 は 27 ジョブ） | — |

## 付録 A. 見積もりの根拠

前回の実行の記録（`logs/runs/vision/<実験>/runner.log`）の、ジョブの所要時間の中央値から見積もった。

- **CIFAR-100 の全パラ**：Tunable MAGMAX の 1 回のマージ（分）。T = 5 / 20 / 50 の順。
  - Label：10 / 16 / 22（[additional_experiments_plan.md](additional_experiments_plan.md) 付録 B）
  - Cos・MMD：16 / 47 / 108（C4 のジョブの中央値の半分）
  - OT：28 / 62 / 125
- **CIFAR-100 の LoRA reuse**：Label は 7 / 7 / 7、OT は 14 / 33 / 69。Cos・MMD は、全パラでの Cos と OT の比から 8 / 25 / 59 とした。
- **ImageNet-R**：前回、zeus03 の ImageNet-R は、CIFAR-100 の見積もりの 1.5〜1.8 倍かかった。そこで CIFAR-100 の 1.65 倍とした。
- **合計**
  - C8：1 seed あたり 332 分 × 3 で約 17 時間
  - C10：594 分 × 3 で約 30 時間
  - C9：約 2 時間
  - R5：C8 の 1.65 倍で約 27 時間
  - R6：C10 の 1.65 倍で約 49 時間
- **N2**：t5-base の全パラの Tunable TIES は、全 26 環境で 1 ジョブ約 9 分だった。LoRA reuse と t5-large はその数倍とした（推定）。CIFAR-100 の Cos・MMD（C6・C7）は実行の記録を受け取っていないので、LoRA reuse の値は推定である。

## 付録 B. 前処理の変更の確認（2026-12-31、zeus03）

- **設定**：ImageNetR-5 の全パラ、seed 3、target 1・6。MAGMAX と Tunable MAGMAX（OT）を `val_preprocess` で 2 回ずつ評価した。
- **決定性**：精度、OT の重み、`num_unaligned` が、2 回で完全に一致した。
- **学習用の前処理での前回の結果との差**
  - MAGMAX：86.7% → 84.9%（target 1）、85.0% → 83.8%（target 6）
  - Tunable MAGMAX（OT）：86.0% → 85.8%、86.1% → 86.3%。ランダム割り当ての修正の影響も含む
- **解釈**：2 環境だけで、評価の乱数（1 環境あたり最大 1.44 ポイント）と同程度の差なので、まだ結論は出せない。Q1 で確かめる。
- **考えられる理由（未確認）**：ImageNet-R の画像は正方形でないものが多い。学習用の前処理は画像のほぼ全体を縮めるのに対し、`val_preprocess` は中央を切り抜くので、端が欠ける。
- **出典**：zeus03 の `/tmp/claude-102268977/s/423205424091/scratchpad/val/run{1,2}/`（一時的な置き場所）と、前回の `full/ImageNetR-5/taskseq_A/`。
