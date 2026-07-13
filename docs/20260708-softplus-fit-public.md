# public_release 2.4.3 softplus フィット移植（2026-07-08）

## 追加

`public_release/scripts/2.4.3_attack_templates/fit_softplus.py`

- 入力: `data/real_violin/annotations/two_lines.json`（5クラス手指定 p0/p1/p2）
- 参照曲線: `output/class_means.json`
- 出力: `output/softplus_fits.json`, `softplus_fits_grid.png`, `softplus_fits_overlay.png`

## σ の決め方

私有 `fit_52A_softplus.py` と同型。`scipy.optimize.curve_fit` で
`(dt01, y1, dt12, y2, sigma)` を同時最適化し、クラス平均との RMSE を最小化。
手指定 p1/p2 + σ=10 ms を初期値。探索範囲 σ ∈ [0.5, 80] ms。

本文の「σを二乗誤差最小で探索」はこのフィットに対応する（別途グリッド探索は不要）。

## 実行

```bash
cd public_release/scripts/2.4.3_attack_templates
../../.venv/bin/python fit_softplus.py --require-reviewed
```

notebook: `attack_templates_softplus.ipynb`（同じ処理・図の確認）

## 2026-07-08 結果（merged 5クラス two_lines 反映後）

| class | σ [ms] | RMSE [dB] |
|-------|--------|-----------|
| pA | 4.9 | 2.865 |
| A | 8.0 | 1.873 |
| S | 12.3 | 1.778 |
| D | 9.5 | 1.498 |
| pD | 9.7 | 1.584 |

私有 `52A_merged/softplus_fits.json` と数値一致（同一 two_lines・同一 class_means 前提）。

## 未了（ステップ2）

`tend_crossing` 図は `2.5.4_tsw_crossing` に softplus 曲線版 savefig を追加する予定。
