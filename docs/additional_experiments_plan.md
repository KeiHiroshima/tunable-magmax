# 追加実験の計画（Neural Networks 版のための再実験）

論文（Neural Networks 版）に載せる性能比較の実験を、すべて QuickGELU の CLIP でやり直すための計画である。
このドキュメントだけを見て、準備から実行・結果の回収までを進められるように書く。

- 作成：2026-12-09（同日に方針を確定して全面改訂）
- 状態（2026-12-09）
  - 流用する結果のコピー（4.2 節）：済み
  - 実装（2 節）：I1〜I7 済み（`70e161b` ほか）。テスト 448 件が通る
  - zeus03 の準備（3.2 節の 1〜5）：済み。`zeroshot.pt`（sha256 `958a49bc…`）と `zeroshot_unpacked.pt`（`c46968df…`）が QuickGELU、`prepare_imagenetr` が `ready`
  - N1：完了（2026-12-09 16:26〜12-10 00:31、18 ジョブすべて成功）。結果を `logs/results-nn/nlp/` にコピー済み
  - zeus03 の試運転（ImageNetR-5、seed 3）：完了（2026-12-09 16:39〜22:03）。確認項目（3.5 節）をすべて満たした。全パラは ICPR 版より全手法で 1.5〜1.8 ポイント高い。マージは zeus01 の CIFAR-100 の見積もりの 1.5〜1.8 倍かかった
  - R1〜R3：完了（2026-12-10 08:06〜12-11 21:10、54 ジョブすべて成功）。ImageNet-R の全パラ・LoRA reuse × T = 5・20・50 の 9 手法がそろった。集計は [results_nn_tables.md](results_nn_tables.md)（全実験の表。CSV は `logs/summaries/results-nn/`）と [imagenetr_qg_results.md](imagenetr_qg_results.md)（ImageNet-R だけの表）。集計の手順は [results_nn_summary.md](results_nn_summary.md)
  - zeus01（C1〜C5）：zeus01 で実行済み。結果を 2026-12-12 に `logs/logs-zeus01.zip` から `logs/results-nn/vision/` に取り込んだ（5,250 ファイル、全手法そろっている）。zeus01 の実行の記録も `logs/runs/vision/` に取り込んだ（全実験 `056acf5`、QuickGELU、全ジョブ成功。`logs/README.md` の記録）
  - zeus01 用の実装（`setup_base_dir.sh`、`cifar_qg_trial.sh`）：済み。zeus01 では pull して 3.3・3.5 節のコマンドを実行するだけ
  - zeus01 の準備（3.3 節）、試運転、C1〜C5：未実行
  - C6・C7・R4（Cos・MMD をすべての画像の設定に広げる。ICPR 版の表 4 を全設定で作り、図 4 の OT を Cos に置き換えるため）：設定ファイルを追加し、dry run で計画を確かめた（2026-12-23、ブランチ `exp/similarity-variants`）。R4 は zeus03 で完了（2026-12-24 10:56〜12-26 23:27、`b94e9a6`、未コミットの変更 0 件、18 ジョブすべて成功）。C6・C7 は zeus01 で実行し、結果 1,440 件を 2026-12-27 に `logs/results-nn-zeus01.zip` から取り込んだ（`logs/README.md` の記録。zeus01 の実行の記録はまだ受け取っていない）。表 4 の形の表と図 4（Cos）は全設定で埋まった
- 関連：[results-and-reruns.md](results-and-reruns.md)（論文の表と出典。案 B の背景）、[imagenetr_plan.md](imagenetr_plan.md)（ImageNet-R の元の計画。この計画で置き換える）、[logs/README.md](../logs/README.md)（結果の置き場所のルール）

---

## 1. 概要

### 1.1 方針（2026-12-09 に確定）

| # | 決定 |
|---|---|
| 方針 | 論文に載せる**性能比較の実験は、すべて QuickGELU で行う**。画像側、学習時の分類ヘッド、評価時の分類ヘッドのすべてを QuickGELU にする（OpenAI の CLIP の重みはこの構造で学習されている。理由は付録 A） |
| D1 | 案 B を確定する：全パラの画像の結果を、すべて現在の実装で出す（ICPR 版の数値は使わない） |
| D2 | Rand Mix と Average を出す |
| D4 | α の実験（図 3）は性能比較ではないので、ICPR 版の結果（もともと QuickGELU、λ = 1.0）をそのまま使う。行い直さない |
| D5 | ImageNet-R は zeus03 で行う |
| D6 | 評価の前処理（学習用の前処理。ランダムな切り抜きを含む）はそのままにする |

### 1.2 何をするか

| 対象 | 状態 | すること | マシン |
|---|---|---|---|
| CIFAR-100 の全パラ（表 2、付録、表 7、図 4） | 学習が GELU、評価が QuickGELU で食い違っている | QuickGELU で**学習し直し**、全手法をマージする。Cos・MMD、M の実験も | zeus01 |
| CIFAR-100 の LoRA reuse（表 4） | 評価時の分類ヘッドだけ GELU | 既存の adapter（QuickGELU で学習済み）で、**全手法のマージと評価をやり直す** | zeus01 |
| ImageNet-R の全パラ・LoRA reuse（表 3、付録、表 4） | 有効な結果がない | 学習し、全手法をマージする | zeus03 |
| NLP の LoRA reuse（表 5） | T5 なので構造の問題はない。Rand Mix・Average がない | Rand Mix・Average だけマージする | zeus03 |
| NLP のそれ以外（表 5） | 有効 | 流用する（コピー済み） | — |
| α（図 3） | ICPR 版（QuickGELU） | 流用する（コピー済み） | — |

全手法 = finetune（Baseline）、Rand Mix、Average、TIES、MAGMAX、Tunable MAGMAX（Label、OT）、Tunable TIES（Label、OT）。

### 1.3 分担と規模

| マシン | 実験 | GPU 時間 | 経過時間の見込み |
|---|---|---|---|
| zeus01（GPU 3 枚） | C1〜C5（CIFAR-100） | 約 85 | 1.5〜2 日 |
| zeus03（GPU 1・2 の 2 枚） | N1（NLP）、R1〜R3（ImageNet-R） | 約 70〜85 | 2〜2.5 日 |

- 分担の理由：zeus01 には、CIFAR-100 の LoRA reuse の adapter と、QuickGELU の `zeroshot.pt`・`zeroshot_unpacked.pt` がある。zeus03 には、ImageNet-R のデータ、NLP のチェックポイントがある。zeus03 の SSD の空きは 265 GB で、ImageNet-R の全パラ（約 126 GB）は入るが、CIFAR-100 の全パラ（約 130 GB）まで学習し直すと足りない。
- 2 台は並行して進める。N1 は T5 だけを使い、実装の変更（2 節）に関係しないので、最初に始められる。
- GPU 時間は、zeus01 の CIFAR-100 の実行ログ（`logs/runs/vision/lora_reuse/`、`logs/runs/vision/tunable_ties/`）の所要時間の中央値から見積もった（付録 B）。

### 1.4 結果の置き場所

新しい結果は、すべて `logs/results-nn/` に置く。今の `logs/results/` には手を加えない。

```
logs/results-nn/
├── vision/ViT-B-16/sequential_finetuning/class_incremental/
│   ├── full/{CIFAR100,ImageNetR}-{5,20,50}/taskseq_A/<merge_fn>/          C1〜C4、R1〜R3
│   ├── lora-reuse/{CIFAR100,ImageNetR}-{5,20,50}/taskseq_A/<merge_fn>/    C1〜C3、R1〜R3
│   ├── ablation_num_tasks/full/CIFAR100-20/taskseq_A/<merge_fn>/          C5
│   ├── alpha_icpr/CIFAR100-{5,20,50}/taskseq_{A,B,C}/*.csv                ICPR 版の α（コピー済み）
│   ├── trial/...                                                          試運転（論文には使わない）
│   └── DEFAULT_NAME/、DEFAULT_NAME-lora-reuse/、trial-lora-reuse/ など       学習時に finetune.sh が書く記録（集計には使わない）
└── nlp/{t5-base/{LSB,LSB-lora-reuse},t5-large/LSB-lora-reuse}/ft-pattern_*/<merge_fn>/   コピー済み＋N1
```

### 1.5 全体の手順

1. 実装（2 節）。zeus03 で行い、テストを通して push する。
2. zeus03：N1 を始める（実装を待たなくてよい）。
3. zeus03 と zeus01：準備（3.2・3.3 節）。
4. 各マシンで試運転（3.5 節）。確認項目を満たしたら本番。
5. zeus03：R1 → R2 → R3。zeus01：C1 → C2 → C3 → C4 → C5。
6. 結果を zeus03 の `logs/results-nn/` に集める（3.7 節）。

---

## 2. 実装計画

すべて zeus03 のリポジトリで行い、`uv run pytest -q test` を通してからコミットする。シェルスクリプトには、テスト（`test_cli_surface.py`）に合わせて新しいロングオプションを書かない。

### I1. QuickGELU でモデルを作る

- 変更：`src/modeling.py` の `ImageEncoder.__init__` で、`pretrained == "openai"` のときに `open_clip.create_model_and_transforms(..., force_quick_gelu=True)` を渡す。
- これで、モデルを新しく作るすべての箇所（`zeroshot.pt` を作るとき、評価時の分類ヘッド `src/heads.py` の `get_classification_head`、データの前処理を取るとき `src/eval.py`）が QuickGELU になる。
- テスト：`ImageEncoder` が QuickGELU のモジュールを持つこと（open_clip の呼び出しを置き換えて、`force_quick_gelu=True` で呼ばれることを確かめる）。

### I2. 全パラの学習を `zeroshot.pt` から始める

- 今は、全パラの最初のタスクだけ `zeroshot.pt` を読まずにモデルを作っている（`src/backends/vision_backend.py` の 175〜177 行目）。これが、学習と評価の構造が食い違った原因である（付録 A.2）。
- 変更：最初のタスクも、`zeroshot.pt`（なければ I1 のモデルで作って保存したもの）を読み込んで始める。学習の出発点と、タスクベクトル τ = θ_t − θ₀ の θ₀ が、同じファイルになる。
- テスト：最初のタスクの開始モデルが `zeroshot.pt` から読まれること。

### I3. 構造の確認

- 変更：学習（`finetune`）とマージ（`merge_and_evaluate`）の最初に、`zeroshot.pt`（LoRA では `zeroshot_unpacked.pt` も）の活性化関数を調べ、QuickGELU 以外が含まれていれば例外で止める。関数は `src/check_checkpoints.py` に置く。
- 変更：`scripts/vision/launch_experiment.sh` が書く `run_info.txt` に、`zeroshot.pt`・`zeroshot_unpacked.pt` の活性化関数を足す（sha256 はすでに書いている）。
- テスト：GELU のモデルを渡すと止まり、QuickGELU なら通ること。

### I4. 結果の書き出し先を変えられるようにする

- 変更：`scripts/vision/finetune.sh` と `scripts/vision/merge.sh` の `log_dir=logs/results/vision/...` を `log_dir=${results_root:-logs/results}/vision/...` にする。`run_parallel_experiment.sh` は環境変数をそのまま渡すので、実験の設定ファイルで `export results_root=logs/results-nn` とすればよい。
- NLP は結果をチェックポイントの横に書くので変更しない（3.7 節で `logs/results-nn/nlp/` にコピーする）。

### I5. 警告をすべて消す設定を見直す

- `warnings.simplefilter("ignore")`（`finetune_splitted.py`、`merge_for_targetdata.py`、`src/merging/task_vector.py`、`src/merging/task_vectors.py`）を外す。試運転のログで大量に出る警告があれば、その警告だけを種類を指定して抑える。QuickGELU の警告（`QuickGELU mismatch`）は抑えない。

### I6. 実験の設定ファイル

3.4 節の内容で次のファイルを作る・直す。

| ファイル | 新規・変更 | 実験 |
|---|---|---|
| `scripts/vision/experiments/cifar_qg_main.sh` | 新規 | C1 |
| `scripts/vision/experiments/cifar_qg_ties.sh` | 新規 | C2 |
| `scripts/vision/experiments/cifar_qg_baselines.sh` | 新規 | C3 |
| `scripts/vision/experiments/cifar_qg_similarity.sh` | 新規 | C4 |
| `scripts/vision/experiments/cifar_qg_num_tasks.sh` | 新規 | C5 |
| `scripts/vision/experiments/imagenetr_lora_reuse.sh` | 変更（案 B、新しいベースのディレクトリ、`results_root`） | R1 |
| `scripts/vision/experiments/imagenetr_tunable_ties.sh` | 変更（同上） | R2 |
| `scripts/vision/experiments/imagenetr_baselines.sh` | 変更（同上。full を足す） | R3 |
| `scripts/nlp/experiments/lora_reuse_baselines.sh` | 新規 | N1 |
| `scripts/vision/experiments/cifar_qg_trial.sh` | 新規 | zeus01 の試運転（3.5 節） |
| `scripts/vision/setup_base_dir.sh`、`scripts/vision/base_dirs/{zeus01,zeus03}.sh` | 新規 | ベースのディレクトリの準備と確認（3.2・3.3 節） |
| `scripts/vision/launch_chain.sh` | 新規 | 実験を順に起動する（3.6 節） |

### I7. 文書

- `logs/README.md`：`logs/results-nn/` の構成と索引を足す。
- `docs/imagenetr_plan.md`：この計画で置き換わったことを冒頭に書く。
- `docs/results-and-reruns.md`（論文側の文書。リポジトリの管理外）：2 節の「ICPR 版と現在の実装で値が異なる原因」に、open_clip の変更（付録 A）を足す必要がある。

---

## 3. 実験計画

### 3.1 共通の設定

| 項目 | 値 |
|---|---|
| モデル | ViT-B/16（OpenAI の重み）。画像側・テキスト側とも QuickGELU（I1〜I3） |
| `MAGMAX_BASE_DIR`（画像） | `/mnt/ssd/KeiHiroshima/tunable_magmax_qg`（両マシンで新しく作る。3.2・3.3 節） |
| `MAGMAX_BASE_DIR`（NLP） | `/mnt/ssd/KeiHiroshima/tunable_magmax`（今のまま） |
| 結果 | `results_root=logs/results-nn` |
| 学習 | 全パラ：lr 1e-5、batch 128、10 epoch、weight decay 0.1、ウォームアップは各タスクの step 数の 10%。LoRA reuse：r = 8、α = 32、q・v、lr 1e-3、ほかは同じ（今の既定値） |
| タスク順序・seed | A、3 / 4 / 5 |
| T | 5、20、50 |
| マージ | λ = 0.5。Tunable 系の類似度は Label（`labels`）と OT（`ot_embedded`）。C4 だけ Cos（`cosine_embedded`）と MMD（`mmd_embedded`） |
| ターゲット環境 | `configs/target_data_config.json`（T=5・20 は 26 環境、T=50 は 25 環境）。C5 だけ `configs/target_data_config_split20.json` |
| ターゲットデータ数 | T = 5 / 20 / 50 で 1000 / 500 / 200。タスクごとの train は 500 件（`merge.sh` の既定値） |
| 評価の前処理 | 今のまま（学習用の前処理。D6） |

### 3.2 zeus03 の準備

1. 実装（2 節）を取り込んだブランチで `uv sync`。
2. ImageNet-R 用のベースのディレクトリを作る。`zeroshot.pt` は QuickGELU のもの、open_clip のキャッシュは open_clip 3.3.0 の重みが入っている今のものを使う。
   ```bash
   Q=/mnt/ssd/KeiHiroshima/tunable_magmax_qg/checkpoints/ViT-B-16
   mkdir -p $Q
   ln -s /mnt/ssd/KeiHiroshima/magmax_offline/checkpoints/ViT-B-16/zeroshot.pt $Q/zeroshot.pt
   ln -s /mnt/ssd/KeiHiroshima/tunable_magmax/checkpoints/ViT-B-16/cachedir $Q/cachedir
   ```
3. `zeroshot_unpacked.pt` を 1 回だけ作る（並列のジョブが同時に作らないように）。
   ```bash
   MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg uv run python -c "
   import types; from src.backends.vision_backend import _ensure_unpacked_zeroshot_checkpoint
   print(_ensure_unpacked_zeroshot_checkpoint(types.SimpleNamespace(model='ViT-B-16')))"
   ```
4. 構造と sha256 を確かめる（どちらも `{'QuickGELU'}` になること）。
   ```bash
   uv run python -c "
   import torch; Q='/mnt/ssd/KeiHiroshima/tunable_magmax_qg/checkpoints/ViT-B-16'
   for f in ('zeroshot.pt','zeroshot_unpacked.pt'):
       m=torch.load(f'{Q}/{f}',map_location='cpu',weights_only=False); print(f,{type(x).__name__ for x in m.modules() if 'GELU' in type(x).__name__})"
   sha256sum /mnt/ssd/KeiHiroshima/tunable_magmax_qg/checkpoints/ViT-B-16/zeroshot*.pt
   ```
5. ImageNet-R のデータとサブセットを確かめる（チェックポイントの確認は、案 B では学習するので外す）。
   ```bash
   MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg uv run python -m src.datasets.prepare_imagenetr --check_variants ""
   ```
   `ready` が出ること。
6. GPU とディスク：GPU 1・2 が空いていること（`nvidia-smi`）、`/mnt/ssd` に 150 GB 以上の空きがあること（ImageNet-R の全パラのチェックポイントが約 126 GB）。
7. 片付け（任意。新しいベースのディレクトリと `logs/results-nn/` を使うので、残っていても実行には影響しない）：`/mnt/ssd/KeiHiroshima/tunable_magmax/.../ImageNetR-*`（ICPR 版へのリンクと、GELU のまま学習した試運転の adapter）、`logs/results/vision/.../full/ImageNetR-*`（ICPR 版からのコピー）、`logs/results/vision/.../trial/`。消す前に確認を取る。

### 3.3 zeus01 の準備

zeus01 ではコードを変えない（5 節）。必要なものはすべてリポジトリにあり、zeus01 では pull して、次のコマンドを実行するだけにする。

```bash
cd ~/tunable-magmax
git status                      # コミットしていない変更がないこと（あれば止めて相談する）
git fetch && git switch exp/imagenet-r-run && git pull
uv sync
bash scripts/vision/setup_base_dir.sh zeus01
```

`setup_base_dir.sh zeus01` は、`scripts/vision/base_dirs/zeus01.sh` の設定で次のことをする（zeus01 以外では何もせずに止まる）。

- `/mnt/ssd/KeiHiroshima/tunable_magmax_qg/checkpoints/ViT-B-16/` に、次のリンクを作る。すでにあるものはリンク先が同じかだけを確かめ、違えば止まる。何も消さず、上書きもしない。

  | リンク | リンク先 | 理由 |
  |---|---|---|
  | `zeroshot.pt` | `magmax_offline` の `zeroshot.pt` | QuickGELU（2026-12-09 に確認） |
  | `cachedir` | `magmax_offline` の `cachedir` | 2026-11 の実行と同じ |
  | `zeroshot_unpacked.pt` | `tunable_magmax` の `zeroshot_unpacked.pt` | QuickGELU（2026-12-09 に確認）。2026-11 の LoRA reuse はこれを元に学習した |
  | `sequential_finetuning/class_incremental/CIFAR100-{5,20,50}-lora-reuse` | 2026-11 の adapter のディレクトリ | QuickGELU で学習済みなので、学習し直さずに使う |

  全パラのチェックポイントはリンクしない（C1 で QuickGELU で学習し直す）。
- `zeroshot.pt`・`zeroshot_unpacked.pt` が QuickGELU であること、SSD の空き（150 GB 以上。全パラのチェックポイントが約 130 GB）、メモリ（256 GB 以上。全パラの T=50 の TIES が 216 GB を使う）、GPU 0〜2 が空いていることを確かめ、sha256 とともに `logs/runs/vision/base_dir_zeus01.txt` に記録する。
- 最後の行が `result: ready` なら準備完了。どれかを満たさなければ `result: NOT ready` で終わる（終了コード 1）。

### 3.4 実験

画像の実験は `bash scripts/vision/launch_experiment.sh <名前>`、NLP は `bash scripts/nlp/launch_experiment.sh <名前>` で起動する。どちらも端末から切り離して動き、実行の記録を `log_dir` に残す。進み具合は `tail -f <log_dir>/runner.log`、止めるのは `kill -- -$(cat <log_dir>/runner.pid)`。終わった学習と評価は飛ばされるので、止めても同じコマンドで続きから再開できる。

画像の設定ファイルの共通部分（以下「共通部分」）：

```bash
export MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax_qg
export MAGMAX_DATA_DIR=/mnt/ssd/KeiHiroshima/data
export results_root=logs/results-nn
export seeds="3 4 5"
export epochs=10
export target_config=target_data_config
export results_prefix=
export ft_log_prefix=DEFAULT_NAME
```

#### zeus01：CIFAR-100

| # | 設定ファイル | 中身（共通部分のほか） | ジョブ | GPU 時間 | 結果 |
|---|---|---|---|---|---|
| C1 | `cifar_qg_main` | `dataset=CIFAR100`、`variants="full lora-reuse"`、`merge_only_variants="lora-reuse"`（full は学習する）、`n_splits_list="50 20 5"`、`merge_fns="finetune magmax masked_magmax_with_targetdata"`、`similarity_metrics="labels ot_embedded"`、`gpu_ids="0 1 2"`、`first_core=0`、`cores_per_worker=8`、`log_dir=logs/runs/vision/cifar_qg_main` | 18 | 約 38（学習 13、マージ 25） | `full/`、`lora-reuse/` |
| C2 | `cifar_qg_ties` | `variants="full lora-reuse"`、`merge_only_variants="full lora-reuse"`、`merge_fns="ties weighted_ties_with_targetdata"`、`similarity_metrics="labels ot_embedded"`、段階は CIFAR-100 の `tunable_ties.sh` と同じ（small：T=20・5、`heavy_jobs='full 20' heavy_workers=2`／large：T=50、`gpu_ids=0`）、`log_dir=logs/runs/vision/cifar_qg_ties` | 18 | 約 19 | 同上 |
| C3 | `cifar_qg_baselines` | `variants="full lora-reuse"`、`merge_only_variants="full lora-reuse"`、`merge_fns="random_mix average"`、`log_dir=logs/runs/vision/cifar_qg_baselines` | 18 | 約 4 | 同上 |
| C4 | `cifar_qg_similarity` | `variants="full"`、`merge_only_variants="full"`、`merge_fns="masked_magmax_with_targetdata"`、`similarity_metrics="cosine_embedded mmd_embedded"`、`log_dir=logs/runs/vision/cifar_qg_similarity` | 9 | 約 22 | `full/` |
| C5 | `cifar_qg_num_tasks` | `variants="full"`、`merge_only_variants="full"`、`n_splits_list=20`、`target_config=target_data_config_split20`、`merge_fns="magmax masked_magmax_with_targetdata"`、`similarity_metrics="labels ot_embedded"`、`results_prefix=ablation_num_tasks`、`log_dir=logs/runs/vision/cifar_qg_num_tasks` | 3 | 約 3 | `ablation_num_tasks/full/` |

| C6 | `cifar_qg_similarity_ext` | `variants="full lora-reuse"`、`merge_only_variants="full lora-reuse"`、`merge_fns="masked_magmax_with_targetdata weighted_ties_with_targetdata"`、`similarity_metrics="cosine_embedded mmd_embedded"`。段階は 4 つ：lora_small（LoRA reuse、T=20・5）→ full_small（全パラ、T=20・5、Tunable TIES だけ、`heavy_jobs='full 20' heavy_workers=2`）→ lora_large（LoRA reuse、T=50、`gpu_ids=2`）→ full_large（全パラ、T=50、Tunable TIES だけ、`gpu_ids=2`）。`log_dir=logs/runs/vision/cifar_qg_similarity_ext` | 18 | 未計測 | `full/`、`lora-reuse/` |
| C7 | `cifar_qg_num_tasks_cos` | C5 と同じで、`merge_fns="masked_magmax_with_targetdata"`、`similarity_metrics="cosine_embedded"`、`log_dir=logs/runs/vision/cifar_qg_num_tasks_cos` | 3 | 未計測 | `ablation_num_tasks/full/` |

- C2〜C5 は C1 の全パラの学習が終わってから起動する（マージだけで、チェックポイントが欠けていると失敗する）。
- C5 の結果は `ablation_num_tasks/` に分けて置く。M の実験だけの結果をまとめておくためである。なお、`target_data_config_split20.json` の target id は 201〜218 で、主の設定ファイル（1〜26）とは重ならない（計画の時点では「重なって飛ばされる」と書いていたが、誤りだった。2026-12-23 に訂正）。
- C2〜C5 の dataset・n_splits_list・gpu 等で書いていないものは C1 と同じ。
- C6 は、C4 で済んでいる全パラの Tunable MAGMAX（Cos・MMD）をマージし直さないように、全パラの段階では `merge_fns` を Tunable TIES だけにする（環境がすべて済んでいても、飛ばす前にタスクベクトルをすべて読み込むため）。T=50 の段階は、計画の時点（2026-12-23）で zeus01 で空いていた GPU 2 で動かす。

#### zeus03：NLP と ImageNet-R

| # | 設定ファイル | 中身 | ジョブ | GPU 時間 | 結果 |
|---|---|---|---|---|---|
| N1 | `scripts/nlp/experiments/lora_reuse_baselines.sh` | `MAGMAX_BASE_DIR=/mnt/ssd/KeiHiroshima/tunable_magmax`、`MAGMAX_OLORA_DATA_DIR=/home/KeiHiroshima/O-LoRA/CL_Benchmark`、`datasets=LSB`、`orders_LSB="4 5 6"`、`seeds="3 4 5"`、`epochs=1`、`target_config=target_data_config_lsb`、`variants="t5-base:lora-reuse t5-large:lora-reuse"`、`finetune=0`、`merge_fns="random_mix average"`、`gpu_ids="1 2"`、`first_core=8`、`cores_per_worker=8`、`log_dir=logs/runs/nlp/lora_reuse_baselines` | 18（各 2 手法） | 約 12〜27 | チェックポイントの横（3.7 節でコピー） |
| R1 | `imagenetr_lora_reuse` | 共通部分、`dataset=ImageNetR`、`variants="full lora-reuse"`、`merge_only_variants=""`（両方学習する）、`n_splits_list="50 20 5"`、`merge_fns="finetune magmax masked_magmax_with_targetdata"`、`similarity_metrics="labels ot_embedded"`、`gpu_ids="0 1 2"`、`first_core=0`、`cores_per_worker=8`、`log_dir=logs/runs/vision/imagenetr_lora_reuse` | 18 | 約 36（学習 12、マージ 24） | `full/`、`lora-reuse/` |
| R2 | `imagenetr_tunable_ties` | R1 と同じ資源・データ、`merge_only_variants="full lora-reuse"`、`merge_fns="ties weighted_ties_with_targetdata"`、段階は small（T=20・5、`heavy_jobs='full 20' heavy_workers=2`）と large（T=50、`gpu_ids=0`）、`log_dir=logs/runs/vision/imagenetr_tunable_ties` | 18 | 約 19 | 同上 |
| R3 | `imagenetr_baselines` | R1 と同じ資源・データ、`variants="full lora-reuse"`、`merge_only_variants="full lora-reuse"`、`merge_fns="random_mix average"`、`log_dir=logs/runs/vision/imagenetr_baselines` | 18 | 約 4 | 同上 |

| R4 | `imagenetr_similarity` | R2 と同じ資源・データ・段階、`merge_fns="masked_magmax_with_targetdata weighted_ties_with_targetdata"`、`similarity_metrics="cosine_embedded mmd_embedded"`、`log_dir=logs/runs/vision/imagenetr_similarity` | 18 | 未計測 | `full/`、`lora-reuse/` |

- R2・R3 は R1 の学習が終わってから起動する。
- GPU 0 の使用は 2026-12-10 に了承を得た。ジョブは、GPU に他のプロセスがいれば空くまで待つ。
- N1 は R1 と GPU を取り合うので、R1 を始める前に終える（N1 は実装の変更を待たずに始められる）。

### 3.5 試運転

本番の前に、各マシンで T=5・seed 3 だけを動かす。結果は `trial/` の下に分ける（本番の評価が「済んでいる」として飛ばされないように）。学習したチェックポイントは本番と同じ場所に書かれ、設定が同じなので本番でそのまま使う。

- zeus01（CIFAR-100）：`scripts/vision/experiments/cifar_qg_trial.sh`（C1 の設定を CIFAR-100-5・seed 3 に絞り、全手法でマージする。GPU 0・1）。
  ```bash
  bash scripts/vision/launch_experiment.sh cifar_qg_trial     # 端末から切り離して動く
  tail -f logs/runs/vision/cifar_qg_trial/runner.log
  ```
- zeus03（ImageNet-R）：2026-12-09 に実施済み（`logs/runs/vision/imagenetr_trial_qg/`）。

確認すること（zeus01 の試運転の結果は zeus03 へ `rsync` して確かめる。3.7 節と同じ方法）：

1. ログに構造の確認（I3）で止まった跡がなく、全パラの学習が `.../tunable_magmax_qg/.../zeroshot.pt` から始まっていること（ログの `Starting from the zero-shot model`）。学習したチェックポイントが QuickGELU であること。
2. 全手法の結果 JSON が 26 環境ぶんあること。
3. 精度の水準（T=5 はウォームアップの違いが小さい。results-and-reruns.md 2 節）：
   - CIFAR-100-5：finetune、MAGMAX、TIES などの平均が、ICPR 版の CIFAR-100-5 とおおむね一致すること（±0.01 程度）。
   - ImageNet-R-5：ICPR 版の ImageNet-R-5 と大きく離れないこと（平均の学習率が 1.3 倍違うので完全には一致しない。2 ポイント以上低ければ構造かデータを疑う）。zeus03 では、全手法で ICPR 版より 1.5〜1.8 ポイント高かった。
4. 所要時間とピークのメモリ（本番の見積もりを直す）。
5. 警告（I5）：QuickGELU の警告（`QuickGELU mismatch`）が出ていないこと。

### 3.6 本番の順番

各マシンで、実験を `scripts/vision/launch_chain.sh` で順に起動する。前の実験が終わってから次を起動し、失敗したジョブがあればそこで止まる。チェーン自体も端末から切り離して動く。

| マシン | 順番 | コマンド |
|---|---|---|
| zeus03 | N1（済み）→ 試運転（済み）→ R1 → R2 → R3 | `bash scripts/vision/launch_chain.sh imagenetr_lora_reuse imagenetr_tunable_ties imagenetr_baselines`（2026-12-10 08:06 に起動） |
| zeus01 | 試運転 → C1 → C2 → C3 → C5 → C4（短いものを先に、長い C4 を最後に） | 試運転を確かめてから `bash scripts/vision/launch_chain.sh cifar_qg_main cifar_qg_ties cifar_qg_baselines cifar_qg_num_tasks cifar_qg_similarity` |

C6・C7・R4（2026-12-23 に追加）：

| マシン | 順番 | コマンド |
|---|---|---|
| zeus03 | R4 | `bash scripts/vision/launch_experiment.sh imagenetr_similarity` |
| zeus01 | C7 → C6（短いものを先に） | pull してから `bash scripts/vision/launch_chain.sh cifar_qg_num_tasks_cos cifar_qg_similarity_ext` |

起動前の確認：`dry_run=1` で計画だけを表示できる（段階のある実験は、段階ごとに設定を上書きして `dry_run=1 bash scripts/vision/run_parallel_experiment.sh`）。

進み具合は `logs/runs/vision/chain_<最初の実験>.log`（どの実験が動いているか）と、各実験の `<log_dir>/runner.log`。終わったら `<log_dir>/status`（段階のある実験は `status.<段階>`）に `FAILED` がないことを確かめる。

### 3.7 結果の回収

zeus03 の `logs/results-nn/` に集める。

```bash
# zeus03 で実行。zeus01 の画像の結果と実行の記録
rsync -a zeus01:tunable-magmax/logs/results-nn/vision/ logs/results-nn/vision/
rsync -a zeus01:tunable-magmax/logs/runs/vision/ logs/runs/vision/

# zeus03 で実行。NLP の結果（チェックポイントの横から。JSON だけ）
for m in t5-base t5-large; do
  rsync -a --include='*/' --include='*.json' --exclude='*' --prune-empty-dirs \
      /mnt/ssd/KeiHiroshima/tunable_magmax/checkpoints/$m/sequential_finetuning/nlp_classification/LSB-lora-reuse/ \
      logs/results-nn/nlp/$m/LSB-lora-reuse/
done
```

回収したら、`logs/README.md` の索引と、results-and-reruns.md の表の出典を更新する。

### 3.8 結果と論文の表の対応

| 論文 | 使う結果 |
|---|---|
| 表 2・付録（CIFAR-100 の全パラ） | C1、C2、C3 の `full/` |
| 表 3・付録（ImageNet-R の全パラ） | R1、R2、R3 の `full/` |
| 表 4（LoRA reuse の平均） | C1〜C3、R1〜R3 の `lora-reuse/` |
| 表 5（NLP） | コピー済みの `nlp/` と N1 |
| 表 6（分析。Tunable MAGMAX と Tunable TIES など） | C1・C2、R1・R2 |
| 表 7（類似度の比較） | C1（MAGMAX、Label、OT）と C4（Cos、MMD） |
| 図 3（α） | `alpha_icpr/`（ICPR 版。注に再掲であることを書く） |
| 図 4（M） | C5 |

---

## 4. 流用する結果

### 4.1 流用するもの

| 結果 | 理由 |
|---|---|
| NLP：t5-base の LSB（全パラ。全手法）、t5-base と t5-large の LSB の LoRA reuse（Rand Mix・Average 以外） | T5 は構造の問題がない。今の実装で作った結果 |
| α（図 3）：ICPR 版 | 性能比較ではない（D4）。もともと QuickGELU |

### 4.2 コピーの記録（2026-12-09、zeus03）

| コピー元 | コピー先（`logs/results-nn/` の下） | ファイル数 |
|---|---|---|
| `logs/results/nlp/t5-base/LSB/` | `nlp/t5-base/LSB/` | 1,683 |
| `logs/results/nlp/t5-base/LSB-lora-reuse/` | `nlp/t5-base/LSB-lora-reuse/` | 1,197 |
| `logs/results/nlp/t5-large/LSB-lora-reuse/` | `nlp/t5-large/LSB-lora-reuse/` | 1,197 |
| `~/magmax-masked/logs/.../(merged)merging_masked_magmax/CIFAR100-{5,20,50}/taskseq_{A,B,C}/`（`.csv` だけ） | `vision/.../alpha_icpr/CIFAR100-{5,20,50}/taskseq_{A,B,C}/` | 378 |

どれも、コピー元と中身が同じことを確かめた（`diff -r`）。α の CSV は、タスク i の重みを α^i に比例させた Tunable MAGMAX（λ = 1.0）と finetune の、各タスクを学習した後のモデルのタスクごとの精度（`acc_*`）と BWT（`bwt_*`）である。α ∈ {0, 0.3, 0.5, 1.0, 1.5, 2.0}。

### 4.3 流用しないもの

- CIFAR-100 の `full`、`lora-reuse`（今の `logs/results/`）：1.2 節のとおり構造が揃っていない。`logs/results/` に残すが、論文には使わない。
- `reproducing`、`legacy/.../reproducing-lora`：GELU。
- ImageNet-R の ICPR 版の結果：案 B（D1）では使わない。原本は `logs/legacy/` にある。

---

## 5. git の運用

- **コードを変えるのは zeus03 だけ**にする。zeus01 は `git pull` するだけで、コミットしない。zeus01 で直す必要が出たら、zeus03 で直して push し、zeus01 で pull する。2 台の実行の記録（`run_info.txt` のコミット）が、リモートの同じ履歴を指すようにするためである。
- **実験が動いている間は、その作業ディレクトリのコードを変えない。** ジョブは始まるたびにその時点のコード（`src/`、`scripts/`、`configs/`）を読む。bash は動いている最中のスクリプトも少しずつ読むので、動いているスクリプトの書き換えは特に避ける。文書（`docs/`、`logs/README.md`）の変更と、新しいファイルの追加は影響しない。実験中にコードを直すなら、`git worktree add` で別の作業ディレクトリを作って直す。
- **起動する前にコミットする。** 起動時の記録は、コミットとコミットしていない差分を残す。コミットしていない変更が 0 件の状態で起動すれば、記録のコミットだけで再現できる。
- **結果は git に入れない。** `rsync` で zeus03 の `logs/results-nn/` に集め、索引の `logs/README.md` は zeus03 だけで更新する。
- 実験とレポートが終わったら、`exp/imagenet-r-run` を `scaling` に向けて PR にする。

## 付録 A. GELU と QuickGELU の調査の結果（2026-12-09）

### A.1 原因

- QuickGELU(x) = x·σ(1.702x) は GELU(x) = x·Φ(x) の近似で、値の差は最大 0.02 程度だが、OpenAI の CLIP はこの構造で学習されている。活性化関数は重みに含まれないので、どちらの構造でも同じ重みを読み込めてしまう。
- 2026-09-15 の環境の移行（`55486f7`）で、open_clip が 2.26.1 から 3.3.0 になった。2.26.1 は `pretrained="openai"` のときに専用の読み込み処理で QuickGELU にしていた（`factory.py` 216〜222 行目、`build_model_from_openai_state_dict(quick_gelu=True)`）。3.3.0 はその処理がなく、`ViT-B-16` の標準の設定（GELU）に重みを入れ、`UserWarning` を出すだけである。どのバージョンで変わったかは確かめていない。
- 警告は `warnings.simplefilter("ignore")` で消えていた。

### A.2 構造の決まり方と、各結果の構造

| 箇所 | 構造を決めるもの |
|---|---|
| 全パラの学習 | 最初のタスクを、その時点の open_clip で作る（`zeroshot.pt` を読まない） |
| LoRA の学習 | `zeroshot.pt` から作った `zeroshot_unpacked.pt` |
| マージと評価の画像側 | `zeroshot.pt`（LoRA は `zeroshot_unpacked.pt`）に λ·τ を足す |
| 評価時の分類ヘッド | その時点の open_clip で作る |

| 結果 | 学習の画像側 | 学習時の分類ヘッド | 評価の画像側 | 評価時の分類ヘッド |
|---|---|---|---|---|
| ICPR 版 | QuickGELU | QuickGELU | QuickGELU | QuickGELU |
| `reproducing`（2026-09、zeus03） | GELU | GELU | GELU | GELU |
| `legacy/.../reproducing-lora`（2026-10、zeus03） | GELU | GELU | GELU | GELU |
| `full`（2026-11、zeus01） | **GELU** | GELU | **QuickGELU** | GELU |
| `lora-merge`、`lora-reuse`（2026-11、zeus01） | QuickGELU | QuickGELU | QuickGELU | GELU |

`full` のチェックポイントが GELU、zeus01 の `zeroshot.pt`・`zeroshot_unpacked.pt` が QuickGELU であることは、zeus01 で確かめた。

### A.3 影響の大きさ

zero-shot の精度（テストデータ全件。決まった前処理）：

| 画像側 | 分類ヘッド | CIFAR-100 | ImageNet-R |
|---|---|---|---|
| QuickGELU | QuickGELU | 68.22 | 77.48 |
| QuickGELU | GELU | 68.27 | 76.88 |
| GELU | GELU | 62.78 | 73.40 |

- QuickGELU の CIFAR-100 の値は、CLIP の論文の値（約 68.7%）とほぼ一致する。
- QuickGELU で学習したチェックポイント（ICPR 版の ImageNet-R-5、最後のタスク、seed 3〜5）を、評価時の分類ヘッドだけ GELU にすると、−0.19、−0.35、−0.01。
- 学習が QuickGELU で評価が GELU（ImageNet-R の試運転）だと、finetune が約 −2.3。

## 付録 B. 規模の見積もりの根拠

zeus01 の CIFAR-100 の実行ログから、1 ジョブ（1 つの T・seed）あたりの所要時間の中央値（分）：

| | T=5 | T=20 | T=50 |
|---|---|---|---|
| 全パラの学習 | 72 | 90 | 102 |
| LoRA reuse の学習 | 54 | 66 | 78 |
| 全パラ：finetune / MAGMAX / TIES | 6 / 6 / 6 | 8 / 9 / 10 | 13 / 14 / 10 |
| 全パラ：Tunable MAGMAX Label / OT | 10 / 28 | 16 / 62 | 22 / 125 |
| 全パラ：Tunable TIES Label / OT | 10 / 17 | 14 / 48 | 12 / 104 |
| LoRA reuse：finetune / MAGMAX / TIES | 5 / 5 / 5 | 5 / 5 / 5 | 4 / 4 / 4 |
| LoRA reuse：Tunable MAGMAX Label / OT | 7 / 14 | 7 / 33 | 7 / 69 |
| LoRA reuse：Tunable TIES Label / OT | 7 / 12 | 8 / 32 | 6 / 64 |

- Rand Mix・Average は MAGMAX と同じ、Cos・MMD は OT と同じとみた。
- ImageNet-R の学習は、画像数が CIFAR-100 の約半分なので、全パラ 1 run 0.6〜0.9 時間とみた。LoRA reuse は T=5 で 25 分を zeus03 で実測した。マージは CIFAR-100 と同じとみた（ターゲットデータ数が同じ）。
- NLP の Rand Mix・Average は、t5-large の LSB の TIES（全テストセットの評価込みで約 46 分）から、1 マージ 20〜45 分とみた。

## 付録 C. zeus03 の手持ち（2026-12-09）

| 種類 | 場所 | 中身 |
|---|---|---|
| CIFAR-100 のチェックポイント | `/mnt/ssd/KeiHiroshima/tunable_magmax/.../CIFAR100-*` | 2026-09・10 の GELU（全パラ、LoRA）。使わない |
| ImageNet-R のチェックポイント | `/mnt/ssd/KeiHiroshima/magmax_offline/.../ImageNetR-*` | ICPR 版（QuickGELU、126 GB）。案 B では使わない |
| QuickGELU の `zeroshot.pt` | `/mnt/ssd/KeiHiroshima/magmax_offline/checkpoints/ViT-B-16/zeroshot.pt` | ICPR 版のもの |
| GELU の `zeroshot.pt`・`zeroshot_unpacked.pt` | `/mnt/ssd/KeiHiroshima/tunable_magmax/checkpoints/ViT-B-16/` | 使わない |
| NLP のチェックポイント | `/mnt/ssd/KeiHiroshima/tunable_magmax/checkpoints/t5-{base,large}/...` | t5-base：LSB、LSB-lora-reuse、StdCL。t5-large：LSB-lora、LSB-lora-reuse、StdCL-lora |
| データ | `/mnt/ssd/KeiHiroshima/data/` | `cifar-100-python`、`imagenet-r`（分割とサブセットあり） |
| 資源 | — | V100 32 GB × 3（GPU 0 は他の利用者が使うことがある）、24 コア（0〜7 は他の利用者用に空ける）、メモリ 376 GB、SSD の空き 265 GB |
