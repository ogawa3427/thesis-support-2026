#!/usr/bin/env python
# coding: utf-8
"""KRR（思念モデル）を学習して data/models/attack_sharpness_krr.joblib に書き出す。

本文 2.3・ファーム（migration/tools/export_for_mcu.py）で採用している KRR を、公開版でも
2.2.2/2.5.1/2.5.3 が読み込む attack_sharpness_krr.joblib として提供するためのエクスポータ。
学習手順は projects/dataAnalysis/48_compare_reg.ipynb の train_kkr と同一
（prefix k ごとに StandardScaler + KernelRidge(RBF) を GridSearchCV で学習）。

バンドルは AttackRegBundle 形式（reg_models が .predict() を持つだけの model-agnostic 構造）で
保存するため、2.5.1/2.5.3 は load_attack_reg でそのまま読める。
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import attack_reg

CSV_DIR = HERE.parent / "data" / "device_performance" / "labeled_takes"
OUT = HERE.parent / "data" / "models" / "attack_sharpness_krr.joblib"
LABELED_CSVS = [
    (CSV_DIR / "20260610155734-rec-shuttle_60_S_1.csv", 0.0),
    (CSV_DIR / "20260610155341-rec-shuttle_60_A_1.csv", 1.0),
    (CSV_DIR / "20260610155141-rec-shuttle_60_D_1.csv", -1.0),
]
CONFIG = {**attack_reg.DEFAULT_CONFIG, "ridge_alpha": 0.1}
GRID = {"kkr__alpha": [0.01, 0.1, 1.0, 10.0], "kkr__gamma": [0.001, 0.01, 0.1, 1.0]}


def main() -> None:
    notes = attack_reg.load_labeled_notes_from_csvs(LABELED_CSVS)
    print(f"学習ノート数: {len(notes)}")

    W = int(CONFIG["window_ms"])
    T_cap = attack_reg._compute_t_cap(notes, W, int(CONFIG["max_prefix_steps"]))
    fm = str(CONFIG["feature_mode"])
    ulp = bool(CONFIG["use_log1p"])
    pairs = attack_reg.build_training_pairs(notes, T_cap=T_cap, window_ms=W, feature_mode=fm, use_log1p=ulp)

    models = []
    for k, (X, y) in enumerate(pairs):
        pipe = Pipeline([("scaler", StandardScaler()), ("kkr", KernelRidge(kernel="rbf"))])
        if len(y) < 5:
            pipe.set_params(kkr__alpha=1.0, kkr__gamma=0.1)
            pipe.fit(X if len(y) > 0 else np.zeros((1, max(X.shape[1], 1))),
                     y if len(y) > 0 else np.array([0.0]))
        else:
            gs = GridSearchCV(pipe, GRID, cv=min(3, len(y)), scoring="neg_mean_absolute_error", n_jobs=-1)
            gs.fit(X, y)
            pipe = gs.best_estimator_
        models.append(pipe)
    print(f"prefix モデル数: {len(models)}  T_cap={T_cap}")

    bundle = attack_reg.AttackRegBundle(
        reg_models=models,
        T_cap=T_cap,
        W_ms=W,
        feature_mode=fm,
        use_log1p=ulp,
        annotation_window_ms=float(CONFIG["annotation_window_ms"]),
        metric_name=str(CONFIG["metric_name"]),
        edge_frac=float(CONFIG["edge_frac"]),
        ridge_alpha=float(CONFIG["ridge_alpha"]),  # KRR では未使用だがバンドル形式のため保持
        clip_output=True,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(bundle.to_dict(), OUT)
    print(f"saved KRR bundle -> {OUT}")


if __name__ == "__main__":
    main()
