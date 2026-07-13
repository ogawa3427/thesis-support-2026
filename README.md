# 公開用データ・スクリプト一式

「入力次元制限下での電子楽器の豊かな演奏表現のためのアルゴリズムとその実装」の本文で参照するデータ・スクリプトを収録する。
トップレベルは `data/` と `scripts/`。`data/` はデータの出所(本デバイス演奏 / 実際のバイオリン)で二分して全節共有し、
`scripts/` は本文の節番号 + 用途でディレクトリ分けする。本文の章を書き進めるたびに対応するものを追加していく。

```
data/
  device_performance/   本デバイスでの演奏データ
    labeled_takes/        鋭さラベル付き学習用テイク3本(sharp/normal/dull、shuttle 収録)の生ログ CSV
    validation_dataset/   アノテーション付き検証データ(生ログ CSV + *.anno.json)
    note_boundary_gt/     ノート境界を人手付与した演奏ログ18本(生ログ CSV + *.gt.json)
  real_violin/          実際のバイオリン演奏データ
    Dataset/              URMP データセット本体(サイズの都合で .gitignore 対象、リポジトリには含めない)
    MOSA/                 MOSA アラインメント・音声(同上、.gitignore 対象。抽出を再実行するレビュワーは各自 DL)
    cache/                音声からの STFT 抽出済みキャッシュ collected.npz(2.4.1 で再生成可能な派生物)
    annotations/          研究者が作成した非演奏データ全般(再生成不能・演奏音声そのもの以外)。
                          採否 picks.json・avg_picks.json、真onset true_onsets.json、鋭さクラス speed_classes.json、
                          2直線テンプレート two_lines.json、MOSA_manifests/(bow_dir 付きノート GT)
  models/               節をまたいで共有する学習済みモデル(再生成可能な派生物)
    attack_sharpness_krr.joblib  鋭さ回帰モデル(KRR〈RBF〉。device_performance のデータで学習、
                          `scripts/export_krr_model.py` で再生成可)
  synth_calibration/    MIDI 音源(SAM2695)の出力較正データ
    expr_db_sweep.json    expr(CC#11) 0-127 の出力 dB スイープ(処理済み。生録音 WAV は非同梱)
scripts/
  pipeline.py ほか   節をまたいで使う共通モジュール(前処理・ノート分割など)
  <節番号_用途>/     その節の集計・分析スクリプト
requirements.txt     スクリプト実行に必要なパッケージ
```

`data/` はデータの出所で二分し(本デバイス演奏 = `device_performance/`、実際のバイオリン = `real_violin/`)、
全節で共有する。`scripts/` 側は本文の節番号 + 用途でディレクトリ分けする。

## セットアップ

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd scripts/<節番号_用途>
../../.venv/bin/jupyter lab   # または notebook を直接実行
```

## 2.2.1_note_split — 連続するパルス列のノート分割（重みの決定と境界検出 F1）

隣接パルス間の距離 $D$ が閾値を超えた箇所をノート境界と判定する方式で、採用した重み
$(w_t, w_n, w_u)$ が境界を正しく検出できることを人手ラベルで検証するデータとスクリプト。
本文 2.2.1 の「訓練データで F1=1.0」「13ms チャタリング例外」の裏付け。
元の分析は `projects/dataAnalysis/08_more_weight_cubed.ipynb`。

- 使用データ: `data/device_performance/note_boundary_gt/`（境界 `start` を人手付与した
  演奏ログ18本、`*.csv` と `*.gt.json` の対）
- `scripts/2.2.1_note_split/data/notes_extracted_est_meta.json` — 採用した重み・閾値
  （F1最大化探索の結果。`pipeline.detect_start_labels` が参照）。
- `scripts/2.2.1_note_split/note_split_weights.ipynb` — 公開共通モジュール
  `pipeline.detect_start_labels`（本文・2.2.2・2.5.1 と同一コード経路）で各遷移の境界を予測し、
  人手 GT との境界検出 F1（厳密一致・許容±2）をファイルごとに算出する。
  距離 $D$ が閾値を境に「ノート内（低）」と「境界（高）」で分離する様子も可視化する。
  出力: `output/note_split_f1.json`、`output/note_split_distance_hist.{pdf,png}`。
  再現値: 全18ファイルで厳密F1・許容F1とも 1.0（within の最大距離 ≪ 閾値100 ≪ boundary の最小距離）。
  `scripts/2.2.1_note_split/` を作業ディレクトリとしてそのまま実行できる。

## 2.2.2_note_end — パルスの途絶によるノート終了の判定

連続するパルス列の途絶でノート終了を検出する際の判定閾値の根拠を確認するデータとスクリプト。
学習用テイク3本の全ノートについて、ノート内の隣接パルス間隔比 Δ[k]/Δ[k-1] の分布を集計し、
通常の演奏中のゆらぎがどこまで大きくなるか(99パーセンタイル)を見て閾値2.0を裏づける。
元の分析は `projects/dataAnalysis/64_delta_ratio_dist.ipynb`。

- 使用データ: `data/device_performance/labeled_takes/`(学習用テイク3本)、
  および `data/models/attack_sharpness_krr.joblib`(Δt 窓の定義を揃えるためにモデルを読む)
- `scripts/2.2.2_note_end/data/notes_extracted_est_meta.json` — ノート分割パラメータ(`pipeline.load_seg_params` が参照)。
- `scripts/2.2.2_note_end/note_end_delta_ratio.ipynb` — 全ノートの Δ[k]/Δ[k-1] (k>=1) を集計し、
  パーセンタイル統計とヒストグラムを出力する notebook(計8425サンプル、99パーセンタイル=1.6)。
  判定閾値2.0はこの分布のほぼ外側に位置する。出力: `output/delta_ratio_dist.{pdf,png}`。
  `scripts/2.2.2_note_end/` を作業ディレクトリとしてそのまま実行できる。
  共通モジュール(`scripts/` 直下の `pipeline.py`, `attack_reg.py`)を使用する。

## 2.2.3_end_reason — 実演奏での判定の評価（NoteOff の終了要因）

検証データ(アノテーション付き16テイク・283ノート)を 2.2.1 のノート分割
(`pipeline.detect_start_labels`、本文・2.2.1・2.3.1 と同一コード経路)に通し、
各ノートの NoteOff が「距離(境界検出 2.2.1)」「時間切れ(途絶判定 2.2.2)」の
どちらで送信されるかをシミュレートして件数を集計する。ノート分割は比率閾値に依存しない
ため一度だけ計算してキャッシュし、比率閾値 r を 0〜10 でスイープして内訳の変化を見る。

- 使用データ: `data/device_performance/validation_dataset/`(`*.anno.json` 付き CSV)
- `scripts/2.2.3_end_reason/end_reason_tally.ipynb` — 上下2部構成の notebook。
  上半分は r=0〜10(0.1刻み)のスイープで3クラス(距離/時間切れ/ノート内誤発火)の件数対決を
  折れ線・積み上げエリアで可視化し、本文図 fig:note-end-eval を出力する。
  下半分は r を1つ選び直し(既定 2.0)、per-file 集計・要約 JSON・全テイクのピアノロール HTML を生成する。
  `scripts/2.2.3_end_reason/` を作業ディレクトリとしてそのまま実行できる。
  出力: `output/end_reason_tally.json`、`output/threshold_sweep.{pdf,png,html}`、
  `output/piano_roll_<csv>.html`(全16テイク)。
  再現値: r=2.0 で 時間切れ241(内テイク末尾16)・距離42・誤発火57。境界検出と時間切れの逆転は r≈4。

## 2.3.1_dataset — 演奏データセットの構築 / KRR の学習と結果

アタック鋭さ回帰モデル(思念モデル)の学習・検証データの構成を確認し、続けて KRR を学習・評価する
データとスクリプト。学習データと検証データは性質が異なる(前者は極端値のみを連続演奏、後者は通常
フレーズへの混在)。本文「学習と結果」の図（fig:krr_scatter, fig:krr_confusion）はここが出所。

- 使用データ: `data/device_performance/`(labeled_takes = 学習3本=129ノート、
  validation_dataset = `*.anno.json` 付き検証=283ノート)
- `scripts/2.3.1_dataset/dataset_composition.ipynb` — 先頭セルで学習/検証 × クラスの件数・ノート長の
  統計を出力。続く Cell 1 で prefix 長 $k$ ごとに KRR を GridSearchCV(α/γ, 3-fold, MAE基準)で学習し
  検証283ノートで MAE=0.201 / corr=0.931 を再現、Cell 2 で散布図 `krr_scatter`、Cell 3 で3乗閾値0.75の
  混同行列 `krr_confusion`(Accuracy=0.777)、Cell 4 でノート内の $\hat{\imath}_A$ 遷移 `krr_intra_note_i` を出力。
  `scripts/2.3.1_dataset/` を作業ディレクトリとしてそのまま実行できる。
  共通モジュール（`scripts/` 直下の `pipeline.py`, `attack_reg.py`）を使用する。

## 2.3.2_regression — 回帰手法の比較

アタック鋭さの思念モデル（回帰）について、Ridge / KRR / SVR の3手法を同一の学習・検証データで
比較するスクリプト。本文 2.3.2 の比較表（tab:reg-compare）はここが出所（KRR 単体の散布図・混同行列は
2.3.1 に移設）。元の分析は `projects/dataAnalysis/48_compare_reg.ipynb`。

- 使用データ: `data/device_performance/labeled_takes/`（学習3本=129ノート）、
  `data/device_performance/validation_dataset/`（`*.anno.json` 付き検証=283ノート）
- `scripts/2.3.2_regression/regression_compare.ipynb` — prefix 長 $k$ ごとに Ridge/KRR/SVR を
  独立学習（KRR/SVR は $k$ ごとに GridSearchCV, 3-fold, MAE基準）、検証283ノートでノート末尾推定値を
  評価する。出力: 比較表 `output/regression_compare.json`。再現値: KRR で MAE=0.201 / corr=0.931 /
  Accuracy=0.777、SVR の F1_sharp=0.082 など、本文の表・記述と一致する。
  `scripts/2.3.2_regression/` を作業ディレクトリとしてそのまま実行できる。
  共通モジュール（`scripts/` 直下の `pipeline.py`, `attack_reg.py`）を使用する。

## 2.3.4_svm_hmm — 先行検討: SVM/HMM 分類とその限界

回帰(KRR)採用以前に試みた、鈍い/鋭いの **2クラス分類** の先行検討を再現するデータとスクリプト。
**現行 KRR とは別データ**(2026-05-19 収録の mhh=鋭い / mll=鈍い、normal クラスなし)を用いる点に注意。

- 使用データ: `data/device_performance/prior_svm_hmm/notes_extracted_est.json`
  (抽出済みノート。スタッカート `_s`(mhh のみ)は除外して使用)
- `scripts/2.3.4_svm_hmm/prior_svm_hmm.ipynb` — 各クラス先頭200本で HMM(GaussianHMM4状態)と
  prefix-SVM(linear)を学習し、残り685ノートで holdout 比較(末Acc HMM0.927/SVM0.945、AUC0.972/0.992、
  分離度1.640/1.630 を再現)。Cell 4 で学習済み SVM を normal 演奏に適用し、出力が ±1 に張り付く
  (|score|>0.9 が80%)ことを可視化 — これが回帰へ移行した動機である。
  出力: `output/prior_svm_hmm_metrics.json`, `prior_svm_hmm_scorek.png`, `prior_svm_normal_saturation.png`。
  依存: `hmmlearn`(requirements.txt に追加済み)。共通モジュール `pipeline.py` を使用する。

## 2.3.5_articulation — 先行検討: アーティキュレーション分類(GRU)の断念

回帰(KRR)採用以前に試みた、スタッカート/アクセント/テヌートの **GRU 多クラス逐次分類** の先行検討を
再現するデータとスクリプト。各 m_event を1ステップずつ GRU に入れ、確率が 0.8 を超えた時点で確定する。

- 使用データ: `data/device_performance/prior_articulation/`
  (`notes_extracted_est.json` = 抽出済みノート、`articulation_labels_est.json` = ノート単位ラベル、
  `csv/` = 生CSV18本。ラベルと整合する抽出済みノートJSONを正典に用いる)
- `scripts/2.3.5_articulation/prior_articulation_gru.ipynb` — GRU(hidden32,1層,4クラス)を学習し、
  逐次推論で **断念理由1「確信度がノート終盤でしか閾値0.8を超えない」** を可視化する。
  再現値: 確信度0.8到達率≈0.26、平均確定タイミング≈0.90(ノート長比)、後半80%以降で確定76%、
  混同行列 acc≈0.57。当時の検証セットは現存しないため 18テイクを層化8:2分割して評価する。
  出力: `output/articulation_gru_result.png`, `output/articulation_gru_metrics.json`。
  依存: `torch`(requirements.txt に追加済み)。

## 2.4.1_transition_extraction — 生MOSAからの遷移切り出し・コーム包絡・採否除外

本文2.4節冒頭の前処理を再現する。生MOSA音源から音符間遷移を切り出し、STFTコーム包絡(dB)を作り、
目視・聴取で付与した採否のうち adopt だけを残す。ここで得た遷移カーブ集合を集約したものが、
2.4.3 / 2.5.2 が読む `data/real_violin/cache/collected.npz` である(本節はその**生成側**)。
元の分析は `projects/realData/myScripts/extract_transition_templates.py`(`collect_transitions`)+
`harmonic_loudness.stft_comb_envelope_db`。

- 使用データ:
  - `data/real_violin/MOSA/`(生音源 `*_audio.wav` + スコア整列 `*_align_notetime.csv`。
    `.gitignore` 対象・約1.6GB。**リポジトリには含めない**。抽出から実行したいレビュワーは
    MOSA データセットを各自 DL してこのパスに置く。無ければ下記フォールバックで動く)。
  - `data/real_violin/annotations/MOSA_manifests/*_notes/manifest.csv` — ノート単位の GT
    (onset/offset/f0/**bow_dir**〈弓の返し方向〉)。MOSA のアノテーションと note isolation の出力
    (＝研究者作成の非演奏データ)なので annotations に同梱する(de1/de2/me4 × yv10 の7テイク)。
  - 採否は `data/real_violin/annotations/picks.json`。
  - フォールバック用に同梱 `data/real_violin/cache/collected.npz`。
- `scripts/harmonic_comb.py` — `harmonic_loudness.py` からコーム包絡の生成に必要な部分だけを移植した
  共通モジュール(soundfile 非依存、numpy/scipy のみ)。`stft_comb_envelope_db` 他。
- `scripts/2.4.1_transition_extraction/transition_extract.py` — manifest/音源/align 読み込み、
  和音(ポリフォニー)除外、音高変化・弓返しのラベリング、先行/後続 f0 の二重コーム包絡抽出
  (t=0=2音のコーム交点、joint 0dB 正規化)+全帯域 Hilbert、`picks.json` による採否除外、
  遷移1本の二重カーブ描画。共通定数・`TransitionRow`・`transition_pick_key`・`load_picks_json` は
  `transition_cache_utils.py` を再利用する(定数のドリフト防止)。
- `scripts/2.4.1_transition_extraction/extract_transitions.ipynb` — 抽出 → 同梱 `collected.npz` との
  bit-exact 一致確認(1271遷移)→ 採否除外(adopt 948本)→ 採用/不採用ギャラリー描画。
  出力: `output/transition_gallery.png`(採用=濃色 / 不採用=淡色)、`output/adopted_transitions.npz`。
  生MOSA音源が無い、または `soundfile` 未導入の環境では同梱 `collected.npz` から動く(抽出はスキップ)。
  `scripts/2.4.1_transition_extraction/` を作業ディレクトリとしてそのまま実行できる。

## 2.4.3_attack_templates — アタック形状テンプレートの作成

実演奏(MOSAデータセット)のノート遷移から、鋭さクラス別の平均アタック曲線(dB)を作り、
それを手指定の2直線テンプレートで簡略化した結果を確認するデータとスクリプト。
元の分析は `projects/dataAnalysis/build_52A_class_means.py` / `generate_52A_two_lines_gallery.py`
(52A パイプライン)。

- 使用データ: `data/real_violin/cache/collected.npz`(2.5.2 と同一の実音源STFT抽出済みキャッシュ、
  2.4.1 で再生成可能)＋ `data/real_violin/annotations/`(人手アノテーション
  `true_onsets.json`・`picks.json`・`avg_picks.json`・`speed_classes.json`、再生成不能)
なお弓返し(01=なし / 11=あり)は、同じ鋭さクラス内で平均アタック形状にほとんど差が
なかったため、既定で統合して pA/A/S/D/pD の5クラスとして扱う(従来の10クラスに分けたい
場合は `--split-machines`)。

- `scripts/2.4.3_attack_templates/build_class_means.py` — 採否 adopt・pitch_change=1 の遷移を、
  耳での速度3分類(急/普/緩)× 目視選抜(avg_pick curr adopt)で pA/A/S/D/pD の5クラスに振り分け、
  弓返し(01/11)を統合して真onset整列(t=0, dB=0)し、クラス平均カーブ `output/class_means.json` を
  生成する(計826ノート)。クラス別のメンバー曲線収集は `collect_class_curves()` に切り出してあり、
  下の重ね描きスクリプトと共有する。`--split-machines` で弓返しを分けた10クラス出力も可能。
- `scripts/2.4.3_attack_templates/plot_class_comb_overlay.py` — pA/A/S/D/pD の5クラスごとに、
  個々の音量カーブを薄い細線で重ね、クラス平均を濃い太線で描く「コム重ね」図。
  太線(平均)がばらつく細線(個々の実演奏)を代表できているかの目視確認用。
  出力: `output/class_comb_overlay.png`。
- `scripts/2.4.3_attack_templates/plot_class_means_overlay.py` — 5クラスの平均アタック曲線を
  1つの軸に色分けして重ねる「5本重ね」図(pA→pD)。クラス間の立ち上がりの鋭さの違いを
  一目で比較する用。52A の softplus overlay に対応する平均カーブ版。
  出力: `output/class_means_overlay.png`。
- `data/real_violin/annotations/two_lines.json` — クラス平均カーブに対して
  対話UI(`generate_52A_two_lines_gallery.py`, `--merge-machines`)で手指定した2直線テンプレート。
  p0=onset固定(0,0)、p1=屈曲点、p2=定常点の3点表現(座標は真onset整列後、t[ms]・dB)。
  弓返し01+11統合の5キー(`pA` … `pD`)。
- `scripts/2.4.3_attack_templates/attack_templates_softplus.ipynb` — アタック形状テンプレート
  作成の全工程を一続きで実行する notebook。Step 1: 平均カーブ + 手指定2直線の確認図
  (`output/attack_templates_two_lines.png`)、Step 2: softplus フィット（σ も curve_fit で
  同時推定）と確認図 (`output/softplus_fits.json`, `softplus_fits_grid.png`,
  `softplus_fits_overlay.png`)。
- `scripts/2.4.3_attack_templates/fit_softplus.py` — softplus フィットのスクリプト版
  （notebook から import される）。
  `scripts/2.4.3_attack_templates/` を作業ディレクトリとしてそのまま実行できる
  (`output/class_means.json` がなければ build スクリプトを自動実行する)。

## 2.5.1_bow_speed — 弓速のパーセンタイル

デバイス演奏の弓速の経験分布を作るためのデータとスクリプト。

- 使用データ: `data/device_performance/`(labeled_takes + validation_dataset。CSV は
  1行 = `タイムスタンプ[ms], 種別(m/k), 値, 補助値`。`m` はエンコーダのパルス、`k` はキーボード入力)、
  および `data/models/attack_sharpness_krr.joblib`(鋭さ回帰モデル: prefix Δt → 連続値 i、
  本文・ファームと同じ KRR〈RBF〉。`scripts/export_krr_model.py` で再生成できる)
- `scripts/2.5.1_bow_speed/data/notes_extracted_est_meta.json` — ノート分割パラメータ(`pipeline.load_seg_params` が参照)。

notebook:

- `bow_speed_timegrid_by_i_class.ipynb` — **ノートオンからの経過時刻 t ごと**の弓速パーセンタイル分布を、
  鋭さ思念の i 5クラス(i = ±1, ±0.5, 0 の最近傍ビン、i は回帰モデルのノート末尾推定値)別に集計する。
  弓速は t_end までに定常にならないことが分かったため(2026-07-04)、アタック/サステインの分布分割は行わず、
  この時刻分解5分布をノートオフまで一貫して使う。標本数が閾値(8ノート)を割った時刻以降は
  最後の有効な分布列を定数延長する。出力: `output/bow_speed_timegrid_5class.{npz,meta.json,png}`。

`scripts/2.5.1_bow_speed/` を作業ディレクトリとしてそのまま実行でき、図は `output/` に保存される。
共通モジュール(`scripts/` 直下の `pipeline.py`, `data_utils.py`, `tone_table.py`, `attack_reg.py`)を使用する。

## 2.5.2_sustain_volume — サステイン中の音量のパーセンタイル

実演奏(MOSAデータセット)のノートについて、中央50%区間(サステインに相当)の curr [dB] 平均を
鋭さクラスで分けずに全ノートまとめて集計する。p99–p1 のレンジを見るのが目的。
元の分析は `projects/dataAnalysis/57_sustain_center50.ipynb`
(実音源STFT抽出パイプラインは `projects/realData/myScripts/extract_transition_templates.py`)。

- 使用データ: `data/real_violin/cache/collected.npz` — 実音源STFT抽出済みキャッシュ(遷移ごとの
  comb 包絡線、生波形は含まない。2.4.1 で再生成可能)。および `data/real_violin/annotations/` の
  `true_onsets.json`・`picks.json`・`avg_picks.json`・`speed_classes.json`(人手アノテーション:
  採否・鋭さクラス。フィルタ用に読むだけでクラス分けはしない、再生成不能)。
  抽出を生波形からやり直す場合は `data/real_violin/Dataset/`(URMP)と `data/real_violin/MOSA/` が必要
  (いずれもローカルには存在するが `.gitignore` 対象でリポジトリには含まれない)。
- `scripts/transition_cache_utils.py` — `extract_transition_templates.py` から
  キャッシュ読み込みに必要な部分のみを切り出した共通モジュール(soundfile 等の抽出依存を除去)。
  2.4.3 と 2.5.2 で共用するため `scripts/` 直下に置く。
- `scripts/2.5.2_sustain_volume/sustain_center50_db.ipynb` — 集計 notebook。
  全ノート合算の統計(mean/p1/p5/p25/p50/p75/p95/p99)とヒストグラム、
  ノート中央そろえのコム重ね図を `output/` に出力する。
  `scripts/2.5.2_sustain_volume/` を作業ディレクトリとしてそのまま実行できる。
- `scripts/2.5.2_sustain_volume/volume_timegrid.ipynb` — **時刻分解版（2026-07-09 追加）**。
  同じノートを「1ノート1標本」ではなく**各時刻 $t$（オンセット基準）の cross-note 分布**として
  集計し、幅 $\mathrm{width}(t)=p_{95}-p_{5}$ の成長曲線 $w_{\mathrm{emp}}(t)=\mathrm{width}(t)/\mathrm{width}_\infty$ を出す。
  2.5.3B が「最初の $\Delta t$ 以降 dev を全開で乗せる」ことの妥当性検証が目的。
  **結果: 幅は約50msで飽和**（26ms で既に0.79、50ms で0.98）。クラス別でも同様（形状差アーティファクトでない）
  ＝実演奏の音量差は立ち上がり直後に分化しており、**全開適用は実測に整合・確信度ランプ $w(t)$ は
  不要**（採用しないことがデータからも正当化）。
  さらに**音量側も弓速側 2.5.1 と対称に $(i,t)$ パーセンタイルグリッド $\mathrm{vol\_db}(p,i,t)$ を構築**
  （`output/volume_timegrid_5class.npz`、i 隣接2ノードブレンド・t 補間・定数延長）。
  現行 2.5.3B のプール分布（時刻/クラス非依存, width≈29dB）との比較で、**S/D はほぼ一致（流用OK）だが
  鋭(A) だけグリッド幅≈52dB＝プールが約2倍過小評価**していることが判明（`grid_vs_flat_by_class.png`）。
  出力: `output/volume_timegrid_bands.png`、`w_emp_vs_ramps.png`、`volume_width_by_class.png`、
  `grid_vs_flat_by_class.png`、`volume_timegrid.json`、`volume_timegrid_5class.npz`。

## 2.5.3B_attack_volume_scaling — アタック領域の音量スケーリング（テンプレ中心 + (i,t) グリッド偏差）

音量を **中心（テンプレート）** と **偏差（そのクラス・時刻の音量分布のパーセンタイル位置）** に分けて
ノート全域を合成する:

$$\mathrm{out}(t) = \mathrm{center}(t) + \mathrm{dev}(t),\quad
  \mathrm{center}(t)=f(\mathrm{clip}(t,0,t_{\mathrm{sw}}(\hat\imath)),\hat\imath),\quad
  \mathrm{dev}(t)=\mathrm{vol}(p(t),\hat\imath,t)-\mathrm{vol}(0.5,\hat\imath,t)$$

- **中心はテンプレート**（2.4.3、手作業レビュー済み）を $d_{50}$ 交点でクランプ。$p=0.5$ で
  $\mathrm{dev}=0$ なので中央値軌道は厳密にテンプレート。$t_{\mathrm{sw}}$ は「テンプレの材料切れ点」
  という導出量（2.6.1）で以降 $\mathrm{center}=d_{50}$、切替処理は無い。
- **偏差は 2.5.2B の $(i,t)$ 音量グリッド由来**（2026-07-09 改訂。旧は時刻/クラス非依存のプール分布
  `dB(p)−d50` だったが、プールは鋭(A) の幅を約2倍過小評価していたため差し替え）。
  入力側 $p(t)$ は 2.5.1 の弓速パーセンタイル（変更なし）。
- 偏差がグリッド由来のため、(1) クラスごとに正しい幅（sharp は広い）、(2) 幅がオンセットで 0 から
  成長する（2.5.2B の $w_{\mathrm{emp}}$、50ms で飽和）ので**偏差がオンセット近傍で自然に小さく、
  確信度ランプ $w(t)$ を陽に入れる必要がない**（$w$ 不要の理由がここで閉じる）。
- 使用データ・上流出力: 2.4.3 `softplus_fits.json`、2.5.1 `bow_speed_timegrid_5class.npz`、
  **2.5.2B `volume_timegrid_5class.npz`（偏差の通貨）**、2.5.3 `percentile_mapping.json`（$d_{50}$・t_sw用）、
  KRR モデル、検証データセット。
- `scripts/2.5.3B_attack_volume_scaling/attack_volume_scaling.ipynb` — 検証283ノートを合成。
  弓速 LPF は全域1本・因果版。出力: `attack_scaling_summary.json`、`validation_hist.png`、
  `attack_scaling_gallery.png`（新=グリッド偏差 赤 / 旧=プール偏差 橙破線 / center テンプレ 青）。
  再現値: クランプ残差 median −0.003dB/max 3.2dB。グリッド偏差 vs 旧プール偏差の差はノート平均
  ~2dB（全クラス拮抗・個別最大10dB、弓速 $p$ が極端なノートで顕在化）。
  確信度ランプ $w(t)$ の検討経緯は `docs/20260708-attack-volume-additive.md`。
  `scripts/2.5.3B_attack_volume_scaling/` を作業ディレクトリとしてそのまま実行できる
  （先に 2.5.2 の volume_timegrid.ipynb を実行して npz を用意すること）。

## 2.7.2_expr_db — MIDI Expression 値と出力音量の対応（expr→dB 較正）

MIDI 音源 SAM2695 の指令 expr（CC#11）と出力音量 dB の対応を較正するデータとスクリプト。
本文 2.7.2「計測結果(SAM2695)」の対数フィット・0dB 基準・逆写像、および図 fig:expr-db はここが出所。
元の分析は `projects/dataAnalysis/50E_expr_to_dB_only_curr.ipynb`（50F は 0dB 基準の再参照版）。

- 使用データ:
  - `data/synth_calibration/rec/rec_*_50E_expr_e###.wav` — スイープ生録音 WAV 128本(約23MB)。
    単音 curr=72(C4)・attack=0・release=0 で expr=0〜127 を1点ずつ600ms鳴らして録音した生波形。
    **2026-07-08 追加同梱**（改ざん疑念を避けるため、処理済みテーブルのみでなく生データも公開）。
  - `data/synth_calibration/expr_db_sweep.json` — 上記生WAVを倍音コーム抽出→plateau
    200–500ms 中央値に落とした処理済みテーブル（各 expr 1点、計128点）。
- `scripts/2.7.2_expr_db/expr_db_calibration.ipynb` —
  1. 生WAV(`data/synth_calibration/rec/`)から `harmonic_comb.stft_comb_envelope_db` で
     倍音コーム包絡を再構成し、plateau 200–500ms 中央値を計算して同梱 `expr_db_sweep.json` と
     **bit-exact 一致を確認**（128点, max abs err=5e-5 dB）。生WAVが処理済みテーブルの捏造でないことの検証。
  2. expr≥7 で `dB=a·log10(expr)+b` をフィットし、expr∈{3,4,5} 平均を 0dB として再基準化。
  出力: `output/expr_db_calibration.{pdf,png}`、`output/expr_db_coeffs.json`。
  再現値: a=39.30, b=−95.10, R²=0.9999, RMSE=0.094, n=121, 0dB基準≈−70.6dB
  → 再基準化 `dB_ref=39.30·log10(expr)−24.47`（本文と一致）。
  `scripts/2.7.2_expr_db/` を作業ディレクトリとしてそのまま実行できる。soundfile/scipy 依存を追加
  （requirements.txt）。

## リポジトリに含めないもの

- `data/real_violin/Dataset/`(URMP 本体、約12GB)と `data/real_violin/MOSA/`(約1.6GB)は
  ローカルには存在するが `.gitignore` 対象。サイズの都合でリポジトリにはコミットしない。
  抽出済みキャッシュ(`data/real_violin/cache/`)は同梱済みなので、notebook の実行自体には影響しない。
