# 公開版 ↔ 私有リポジトリ 突き合わせ表

公開版（`public_release/`）の各スクリプトが、私有リポジトリ（`projects/`）のどの分析に対応するかの
対照表。公開版は本文で参照する部分だけを、再現可能な最小データとともに切り出したもの。
公開版でファイル名を変えている場合はここに記す。

本文の「モデル構築・値の傾向」の主張に対する裏付けスクリプトの網羅状況（G0〜G4）も併記する。
洗い出しの経緯は本文レビュー（2026-07-06）による。優先度と実施順は `PLAN.md` を参照。

## 対照表

| 本文の節 | 公開版 | 私有の出所 | 状態 |
|---|---|---|---|
| 2.2.1 連続するパルス列のノート分割 | `scripts/2.2.1_note_split/note_split_weights.ipynb` | `projects/dataAnalysis/08_more_weight_cubed.ipynb` | ✅ 同梱・再現確認（GT18本で境界検出 F1=1.0） |
| 2.2.2 パルスの途絶によるノート終了 | `scripts/2.2.2_note_end/note_end_delta_ratio.ipynb` | `projects/dataAnalysis/64_delta_ratio_dist.ipynb` | ✅ 同梱・再現確認（8425サンプル, p99=1.60） |
| 2.2.3 実演奏での判定の評価（終了要因） | `scripts/2.2.3_end_reason/end_reason_tally.ipynb` | 検証データを 2.2.1/2.2.2 パイプラインに通した終了要因集計（新規） | ✅ 同梱・再現確認（283ノート, r=2.0 で時間切れ241/距離42/誤発火57）。本文 fig:note-end-eval（比率閾値スイープの積み上げエリア＋誤発火対数）を出力。全16テイクのピアノロール HTML も生成 |
| 2.3.1 演奏データセットの構築 / KRR 学習と結果 | `scripts/2.3.1_dataset/dataset_composition.ipynb` | （データセット構成の集計）＋ `projects/dataAnalysis/48_compare_reg.ipynb`（KRR 部） | ✅ 同梱・再現確認（train=129, val=283）。**2026-07-08: KRR 学習（α/γ GridSearch）・krr_scatter・3乗閾値0.75の krr_confusion を本文2.3.1「学習と結果」に合わせてここへ移設。MAE0.201/corr0.931/Acc0.777 を再現**。本文 fig:krr_scatter / fig:krr_confusion の出所 |
| 2.3.2 回帰手法の比較 | `scripts/2.3.2_regression/regression_compare.ipynb` | `projects/dataAnalysis/48_compare_reg.ipynb` | ✅ 同梱・再現確認（Ridge/KRR/SVR 比較表 tab:reg-compare: KRR MAE0.201/corr0.931/Acc0.777, SVR F1_sharp0.082）。**2026-07-08: KRR 単体の散布図・混同行列は 2.3.1 へ移設し、本 notebook は比較表専用に**。dull CSV パスの誤り（`..155141..A_1`→`..155141..D_1`）も修正 |
| 2.3.4 先行検討 — SVM/HMM分類とその限界 | `scripts/2.3.4_svm_hmm/prior_svm_hmm.ipynb` | `projects/dataAnalysis/28_create_untiL_1s_models.ipynb`（23_hmm/24_SVM 統合） | ✅ **2026-07-08 新規同梱・再現確認**。2クラス mhh/mll（**現行KRRとは別データ**、2026-05-19収録・スタッカート除外）の Δt prefix で HMM(GaussianHMM4状態)+prefix-SVM を学習、holdout 685ノートで比較（末Acc HMM0.927/SVM0.945・AUC0.972/0.992・分離度1.640/1.630、`research_overview` と完全一致）。抽出済みノート `data/device_performance/prior_svm_hmm/notes_extracted_est.json` を同梱。Cell4 で normal に適用し ±1 飽和（\|score\|>0.9 が80%）を実証＝回帰移行の動機。**hmmlearn 依存を追加**（requirements.txt） |
| 2.3.5 先行検討 — アーティキュレーション分類の断念 | `scripts/2.3.5_articulation/prior_articulation_gru.ipynb` | `projects/dataAnalysis/12A_claude_train_simpleGRU.ipynb` | ✅ **2026-07-08 新規同梱・再現**。GRU(hidden32,1層)で none/staccato/accent/tenuto を逐次分類（2026-05-05 rec-4-* 18テイク・664ノート）。**断念理由1** を可視化: 確信度0.8到達はわずか26%、平均確定タイミング0.899（ノート約9割地点）、76%が後半80%以降でしか確定せず→序盤判別できない。混同行列 acc≈0.57（staccato 正解0）。当時の検証セットは現存しないため層化8:2分割で評価（本文の数値は元々「(要出典)」で定性的）。抽出済みノートJSON＋ラベル＋生CSV18本を同梱。**torch 依存を追加**（requirements.txt） |
| 2.4.1 生MOSA→遷移切り出し・コーム包絡・採否除外 | `scripts/2.4.1_transition_extraction/`（`transition_extract.py` + `extract_transitions.ipynb`）＋`scripts/harmonic_comb.py` | `projects/realData/myScripts/extract_transition_templates.py`（`collect_transitions`）＋`harmonic_loudness.stft_comb_envelope_db` | ✅ **2026-07-08 新規同梱・再現確認**。本文2.4節冒頭の前処理（切り出し／STFTコーム包絡／採否除外）を公開スクリプト化＝同梱 `collected.npz` の**生成側**。生MOSA音源(`data/real_violin/MOSA/`)+同梱 manifest(bow_dir GT付き7テイク)から抽出し、同梱 `collected.npz` と **bit-exact 一致（1271遷移, max abs err=0）**。`picks.json` で不採用をはねて adopt 948本。ギャラリー(採用=濃色/不採用=淡色)。soundfile 未導入/音源無しでも同梱cacheでフォールバック |
| 2.4.2 基準値の設定（真オンセット＝t=0・0dBオフセット） | `scripts/2.4.2_baseline_alignment/`（`baseline_alignment.py` + `.ipynb` ＋ `plot_baseline_alignment.py`） | 手動アノテーション `data/real_violin/annotations/true_onsets.json` を `collected.npz` に適用する基準揃え | ✅ 同梱。MOSA 由来のノート開始時刻と波形立ち上がりのズレを真オンセットで補正し t=0・0dB にオフセット（2.4.3 以降の平均・比較の前処理）。before/after 可視化 `output/baseline_alignment_before_after.png` と `summary.json` を出力。本文 2.4.2「基準値の設定」の裏付け（図は本文未掲載）。**2026-07-13: 本文パス引用と本対照表への記載漏れを補填** |
| 2.4.3 アタック形状テンプレート | `scripts/2.4.3_attack_templates/` | `projects/dataAnalysis/52A`（`build_52A_class_means.py` / `generate_52A_two_lines_gallery.py` / `fit_52A_softplus.py`） | ✅ 同梱（class means・2直線・**softplus_fits.json**）。対話UIは非同梱（結果 JSON のみ） |
| 2.5.1 弓速のパーセンタイル | `scripts/2.5.1_bow_speed/bow_speed_timegrid_by_i_class.ipynb` | `projects/dataAnalysis/61_attack_dev.ipynb` | ✅ 同梱（時刻分解5クラス弓速分布） |
| 2.5.2 サステイン音量のパーセンタイル | `scripts/2.5.2_sustain_volume/sustain_center50_db.ipynb` | `projects/dataAnalysis/57_sustain_center50.ipynb` | ✅ 同梱（p95-p5=30.4dB, p99-p1=57.3dB） |
| 2.5.2B 時刻分解した音量分布（幅の成長 = w_emp(t)） | `scripts/2.5.2_sustain_volume/volume_timegrid.ipynb` | 2.5.2 と同データ（collected.npz+annotations）を時刻分解 | ✅ **2026-07-09 新規**。各時刻 t（オンセット基準）の cross-note 音量分布と幅 width(t)=p95−p5 の成長 w_emp(t)=width(t)/width_∞。2.5.3B の「最初のΔt以降 dev 全開」の妥当性検証。**結果: 幅は約50msで飽和**（26ms=0.79/50ms=0.98）、クラス別でも同様＝形状差アーティファクトでなく実演奏の音量差が立ち上がり直後に分化→全開適用を支持・確信度ランプ w(t) は不要とデータが示す。飽和幅≈33dB は 2.5.2 の p95−p5=30.4dB と整合。**さらに音量側も弓速側 2.5.1 と対称に (i,t) パーセンタイルグリッド `vol_db(p,i,t)` を構築**（`output/volume_timegrid_5class.npz`）。現行 2.5.3B のプール分布（時刻/クラス非依存 width≈29dB）と比較: S/D はほぼ一致（流用OK）だが**鋭(A) だけグリッド幅≈52dB＝プールが約2倍過小評価**（`grid_vs_flat_by_class.png`）＝クラス差は「中央値の dull アーティファクト」だけでなく「sharp の幅」にもあった。採用選択肢: 完全対称直読み `out=vol_db(p,i,t)` or spread のみ差し替え、は要判断 |
| 2.5.3 パーセンタイル対応 | `scripts/2.5.3_percentile_mapping/percentile_mapping.ipynb` | （弓速×音量パーセンタイル突合） | ✅ 同梱・再現確認（表 tab:percentile-map の数値）。**2026-07-07 再改訂**: 音量側は3クラス（`11/pD,11/S,11/pA`）の標本をプールした共通分布を正典に（0706 のクラス別集計は参考値として出力に残す）。クラス差は実質 dull のみで、pD の上昇形状ゆえ中央50%窓平均が定常値より高く出るアーチファクトのため。私有 62 の `db_all` と完全一致（n=194, d50=26.93 dB, p1〜p99=11.4〜56.3）。出力 `output/percentile_mapping.json` の `d50_pooled` を 2.5.4 が参照する |
| 2.6.1 $t_{\mathrm{sw}}$ の決定（テンプレート∩d50交点） | `scripts/2.6.1_tsw_crossing/tsw_crossing.ipynb` | `projects/dataAnalysis/62_all_all_dev.ipynb`（cell-c3-tend-crossing） | ✅ 同梱（2026-07-09 に 2.5.4 から改番）。2.4.3 の `two_lines.json`（$p_1,p_2$）と 2.5.3 の `d50_pooled`（共通、2026-07-07）から交点を計算し旧 $t_{\mathrm{sw}}$（`a_liner_05_merged_seed.json` の `t_clip_ms`、非公開のため値のみ定数として引用）と比較。normal は d50 が第2線分レンジ外で交点なし→旧値300ms保持となり、**0706 に記録した private/public の normal 食い違い（300 vs 235.8ms）は共通化で解消**。他クラスは直線近似・点集合の差で私有値（106/278/83/129ms）と数十ms差（public: 119/279/66/145ms）。詳細: `docs/20260706-62-tend-d50-crossing.md` |
| 2.5.3B アタック領域の音量スケーリング（テンプレ中心 + (i,t) グリッド偏差） | `scripts/2.5.3B_attack_volume_scaling/attack_volume_scaling.ipynb` | `projects/dataAnalysis/62_all_all_dev.ipynb`（build_note_data） | ✅ **2026-07-09 確定**。`out(t) = center(t) + dev(t)`。center=テンプレ（2.4.3、手作業レビュー済み）を d50 交点でクランプ、p=0.5 で dev=0 ゆえ中央値軌道は厳密にテンプレ。**dev は 2.5.2B の (i,t) 音量グリッド由来** `vol(p,i,t)−vol(0.5,i,t)`（旧は時刻/クラス非依存プール `dB(p)−d50` だったが鋭Aの幅を約2倍過小評価→差し替え）。入力側 p(t) は 2.5.1 弓速（変更なし）。偏差がグリッド由来なので (1) クラス別に正しい幅、(2) 幅がオンセット0から成長（2.5.2B の w_emp、50msで飽和）＝**偏差がオンセット近傍で自然に小さく確信度ランプ w(t) を陽に入れる必要がない（w 不要の理由がここで閉じた）**。t_sw は「テンプレの材料切れ点」導出量（2.6.1）。検証283ノート（**2026-07-26 再実行値**）: クランプ残差 median −0.000/max 2.3dB、グリッド偏差 vs 旧プール偏差の差はノート平均 1.58dB（dull 1.64 / normal 1.38 / sharp 1.93、弓速pが極端なノートで顕在化）、t_sw=110/262/300/106/169 ms。旧記載（median −0.003/max 3.2dB、~2dB、t_sw 133/294/300/69/152）は **2026-07-10 の y0 床カット前**の値で、d50 が 26.93→25.91 dB（n=194→189）へ動いた分の差。合成式・テンプレート（softplus フィット）自体は不変（旧 d50=26.93 を入れると旧 t_sw が厳密に再現する）。**2026-07-26: `softplus_fits.json` の日本語キー起因の `KeyError: 'pD'` を修正**（共通ローダ `scripts/attack_template.py` 経由に変更。2.7.3 / 4_note_traces も同ローダへ統一し、両者の出力は bit-identical を確認）。上流依存に 2.5.2B npz が追加。付随して 2.5.3 出力 json に `volume_db_pooled_sorted`（n=194 昇順配列）追加（既存キー不変）。w(t) 検討経緯: `docs/20260708-attack-volume-additive.md` |
| 2.7.2 MIDI expr→dB 較正（計測結果） | `scripts/2.7.2_expr_db/expr_db_calibration.ipynb` | `projects/dataAnalysis/50E_expr_to_dB_only_curr.ipynb`（50F=0dB再参照） | ✅ 同梱・再現確認（a=39.30, b=−95.10, R²0.9999, RMSE0.094, n121, dB_ref=−24.47）。**2026-07-08: 生WAV(`data/synth_calibration/rec/`, 128本・23MB)を追加同梱**。notebook内で生WAVから倍音コーム抽出→plateau中央値を再計算し、同梱テーブルとbit-exact一致(max abs err=5e-5dB)を検証してから fit |
| 3.3.1 アタック思念の伝送を検証する聴取実験 | `scripts/3.3_experiment/listening_2afc.ipynb`（＋集計プリミティブ `listening_2afc.py`） | `projects/boubaKiki/`（刺激生成 `build_manifest_live.py` / `build_manifest_exp2.py`、提示UI `index.html`+`experiment.js`、回答ログ `results/`） | ✅ **2026-07-30 新規同梱・再現確認**。被験者2名（S1/S2 に匿名化）× exp1 40刺激 / exp2 38刺激 = 156試行。**主要な結果は帰無**: 正答率は全体 78/156 = 50.0%（$p=1.00$）、被験者・実験別でも 47.4〜55.3% で全て $p>0.6$ ＝ アタック思念の伝送は検出できなかった。混同行列の4セルもほぼ等分（exp1 21/19・22/18、exp2 19/19・18/20）＝一方の図形への反応バイアスではなく回答が正解と単に無関係。一方で**回答は音高でほぼ決定**しており、nyon(尖)回答率が G4 0% → D5 50% → E6 100% と単調（各音高の GT 配分は 8:8 均等なので刺激の偏りではない）。exp1 と exp2 でこの曲線がほぼ完全に重なる＝ exp2 の音量正規化は音高効果を動かさない＝ラウドネスの交絡ではなく音高そのものが手がかり。被験者間一致は有意（exp1 $\kappa=0.409$ $p=0.0062$ / exp2 $\kappa=0.551$ $p=0.0005$）＝2名は偶然ではなく同じ手がかりを一貫して使っていた。音高を統制しても GT 効果は出ない（音高別 43.8〜56.2%、全て $p>0.59$。中間 B4+D5+A5 でも 46/92 = 50.0%）。**G4/E6 の 50.0% は測定不能の意**（回答が一定＝G4 全32試行バーン・E6 全32試行ニョーン。正解ラベルが 16:16 均等配分なので回答が一定なら正答率は機械的に 50% になり、伝送の有無どちらとも矛盾しない床効果・天井効果）。**exp2 の `exprDb` は独立変数として使えない**（単一閾値で GT を 100% 分離できる設計値＝相関は設計上の副産物）。**本文 3.3.1 は現在プレースホルダ（`scripts/3.3.1_???/`）のままなので、本結果に合わせた書き直しが必要**。刺激の出所テレメトリも `data/listening_experiment/stimuli_log/` に同梱。クラス名は実験実装時の `bouba`/`kiki` から `nyon`(ニョーン・鈍・尖った図形)/`ban`(バーン・鋭・丸い図形) へ公開時に置換（語の一般的な連想と図形の対応が逆で紛らわしいため。置換・匿名化は `projects/boubaKiki/export_public.py`）。出力: `output/listening_2afc.json`、`output/nyon_rate_by_pitch.{pdf,png}`、`output/listening_confusion.{pdf,png}`、`output/listening_confusion_by_pitch.{pdf,png}`（音高別5枚）、本文 `tab:listening-confusion` の LaTeX（`confusion_latex()` が組み立てたものをセル出力に print。数字を手打ちしない） |
| （節横断・検証用）検証データ全ノートの中間表現トレース | `scripts/4_note_traces/note_traces.ipynb` | `projects/migration/tools/live_scope.py`（実機テレメトリ版の同趣旨ビュー。あちらは `note_idx` 依存で val CSV を食えない） | ✅ **2026-07-25 新規**。検証283ノートを 1ノート1枚の4段PNGに（弓速 生+因果LPF / $\hat\imath_A$ 生+因果LPF / 音量パーセンタイル p / dB=center・vol(p,i,t)・vol(0.5,i,t)・out）。合成ロジックは 2.5.3B と同一で、差分は「検証統計を出さず全系列を保持して全ノート書き出す」点のみ。本文の図には未使用（段ごとの通し確認用）。出力: `output/notes/*.png`（283枚・約52MB、`.gitignore` 対象＝再実行で生成）、`output/notes_index.json`、`output/notes_contact_sheet.png`。**副産物**: 2.4.3 が書き出す `softplus_fits.json` のクラスキーが日本語（極鈍/鈍/普/鋭/極鋭）で、ASCII キー（pD/D/S/A/pA）を直に引く 2.5.3B は現状の同梱 JSON では KeyError になることが判明（本 notebook 側は正規化して回避）。→ **2026-07-26 恒久対応**: 正規化ローダを `scripts/attack_template.py` に切り出し、本 notebook・2.5.3B・2.7.3 の3消費者すべてをそこ経由に統一（2.4.3 の出力形式は据え置き）。本 notebook は変更後に再実行し `notes_index.json` が bit-identical であることを確認済み |

## 証拠欠損チェック（G0〜G4, 2026-07-06 洗い出し）

本文で数値・図表を主張しているのに公開版に裏付けが無かった箇所。G0=KRR差し替え＋下流再生成の方針
（ユーザ承認）。G1〜G4 は全て補填する。

| ID | 本文箇所 | 主張・数値/図表 | 私有の出所 | 状態 |
|---|---|---|---|---|
| G0 | 2.3・3.hardware | 採用モデルは KRR（ファーム `migration/tools/export_for_mcu.py` も KRR 焼き込み）。だが公開同梱 `model/reg_test.joblib` は Ridge（三角バンク）＝古い代理 | notebook48 / export_for_mcu.py | ✅ 対応済み。`scripts/export_krr_model.py` で KRR を AttackRegBundle 形式に書き出して差し替え、2.5.1/2.5.3 を再実行、本文 fig:bow-speed-timegrid（定数延長 770〜1260ms に更新）・tab:percentile-map（弓速列を KRR i分類で再計算）・図を更新。音量列は実音源由来で不変。**2026-07-08: `export_krr_model.py` の dull CSV パス誤り（`..155141..A_1`→`..155141..D_1`）を修正**（誤パスは存在せず再実行時 FileNotFoundError になっていた。既存 `reg_test.joblib` は正パスで生成済みのため差し替え不要） |
| G1 | 2.3.1 学習と結果 | KRR学習(GridSearch)・MAE0.201/corr0.931・krr_scatter・3乗閾値0.75・krr_confusion・Acc0.777 | 48_compare_reg | ✅ **2026-07-08 `2.3.1_dataset` へ移設**（本文2.3.1「学習と結果」に節構造を合わせた）。Cell2で α/γ GridSearch 学習、Cell3/4 で散布図・混同行列を生成し本文値を再現 |
| G2 | 2.3.2 回帰手法の比較 | Ridge/KRR/SVR の MAE/corr/F1マクロ表・F1_sharp0.082 | 48_compare_reg | ✅ `2.3.2_regression`（比較表専用に整理）で対応済み |
| G3 | 2.7.2 MIDI expr→dB 較正 | 対数フィット dB=39.30·log10(expr)−95.10・R²0.9999・RMSE0.094・n121・0dB基準−24.47・expr_db_calibration図 | 50E_expr_to_dB_only_curr / 50F_expr_to_dB_cc3to5_ref | ✅ `2.7.2_expr_db` で対応済み。128WAVにSTFT抽出を実走して正典係数を確定→本文と完全一致（39.30/−95.10）。**50F header の 38.70/−91.44 は旧run で、本文は正しい**（本文修正不要）。**2026-07-08: 生WAV128本(23MB)も同梱に変更**（改ざん疑念を避けるため。notebook冒頭でbit-exact再現を検証してから処理済みテーブルでfit） |
| G4 | 2.2.1 ノート分割の重み決定 | 距離D の重みランダム局所探索・訓練F1=1.0・13msチャタリング例外 | 08_more_weight_cubed / 03_param_search | ✅ `2.2.1_note_split` で対応済み。境界GT18本（`note_boundary_gt/`）を新規同梱し、公開 `pipeline.detect_start_labels`（採用重み）で全18本 F1=1.0 を再現。重み探索そのものは大規模なランダム探索のため非同梱で、結果の重み（seg params meta）が F1=1.0 を満たすことを検証する形にした |

## 命名メモ（公開版で改名したもの）

- 2.2.1 / 2.2.2 / 2.3.2 / 2.7 は本文の節番号＋用途で命名（既存の 2.3.1 / 2.4.3 / 2.5.x に倣う）。
  私有側の通し番号（08, 48, 50E, 64 等）は使わず、本文節番号に揃えている。
- `scripts/export_krr_model.py` — 思念モデル KRR を学習して
  `data/models/attack_sharpness_krr.joblib` を書き出すエクスポータ（G0 対応で新設）。
- **2026-07-08: モデル置き場を `data/models/` に一本化**。同一内容（MD5一致）の
  `data/models/attack_sharpness_krr.joblib`（2.3.1/2.3.2 が学習・参照）と
  `data/device_performance/model/reg_test.joblib`（export_krr_model.py が書き出し、2.2.2/2.5.1/2.5.3
  が参照）が重複していたため、後者を削除して前者へ統一。参照4箇所＋`export_krr_model.py` の
  `OUT`＋`attack_reg.py` の既定パス定数を repoint。ついでに 2.5.1 setup にも同型の学習CSV誤り
  （`155141..._A_1`→`_D_1`）を発見・修正（2.5.3 と同根、既存出力の n_notes 内訳は不変）。
- **2026-07-08: `data/real_violin/annotations/` に研究者作成の非演奏データを統一集約**。方針＝「私（研究者）
  から出てきたもので、演奏音声そのもの以外」は全部ここに置く。再生成可能な抽出結果 `collected.npz` だけ
  cache/ に残す。集約物: 採否 `picks.json`・`avg_picks.json`、真onset `true_onsets.json`、鋭さクラス
  `speed_classes.json`、2直線テンプレート `two_lines.json`（旧 `scripts/2.4.3/data/`）、
  `MOSA_manifests/*_notes/manifest.csv`（bow_dir 付きノート GT、旧 `scripts/2.4.1/data/MOSA/`）。
  参照側（2.4.1/2.4.3/2.5.2/2.5.3/2.5.4）は `ANNO_DIR` で repoint、全 notebook 再実行で数値不変を確認
  （2.5.4 t_sw=119/279/300/65/145ms・2.4.1 bit-exact 1271 遷移とも一致）。
  生MOSA音源（`data/real_violin/MOSA/`）は非同梱＝レビュワーが各自 DL する前提。
- **2026-07-08: 2.5.3 setup の学習CSV パス誤りを修正**（`155141..._A_1`→`_D_1`、G0 で export 側は既修正・
  本 notebook は取り残されており再実行で FileNotFoundError になっていた）。D_1（dull take）で再実行し
  tab:percentile-map の数値（d50_pooled=26.93, 弓速 i=−1.0/+1.0 列等）が従来の同梱出力と完全一致＝本文影響なし。
  私有の `migration/tools/export_for_mcu.py` の KRR 学習部と同一手順。
- **⚠️ 2026-07-26 に判明: 上記 d50_pooled=26.93 / n=194 は 2026-07-10 の y0 床カット前の値**。
  カット後の同梱 `percentile_mapping.json` は n=189, d50=25.91, 音量列 p1〜p99=11.36〜43.93 で、
  本文 表 tab:percentile-map の音量列（11.4/14.3/17.2/22.3/26.9/31.4/37.7/43.1/56.3）と一致しない
  （弓速の5列は全て一致）。カット時に更新したのは 表 tab:output-range のみで tab:percentile-map は
  取り残されている。当該節 `\subsubsection{パーセンタイル対応による音量出力}` は `%signed` のため
  本文側は未修正＝**要人間判断**（PLAN.md「未処理」参照）。

## 非同梱（サイズ・再現性の都合）

- `data/real_violin/Dataset/`（URMP 約12GB）・`data/real_violin/MOSA/`（約1.6GB）は `.gitignore` 対象。
  STFT 抽出済み `data/real_violin/cache/collected.npz`（2.4.1 で再生成可能な派生物）と、
  人手アノテーション `data/real_violin/annotations/`（採否 picks・avg_picks、真onset、鋭さクラス。
  再生成不能ゆえ cache と分離）は同梱済みで notebook 実行には十分。
- G3 の expr スイープ生録音は、当初は処理済みテーブルのみで非同梱の方針だったが、
  **2026-07-08 撤回**: 生データ無しでは再現不能性・改ざん疑念を招くため
  `data/synth_calibration/rec/rec_*_50E_expr_e*.wav`（128本, 約23MB）を同梱に変更した。
