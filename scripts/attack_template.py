"""アタック形状テンプレート（2.4.3 softplus フィット）の共通ローダ。

2.4.3 `fit_softplus.py` はクラス名を**表示用の日本語**（極鈍/鈍/普/鋭/極鋭）で
`output/softplus_fits.json` に書き出す（図のラベルと同じ語彙）。一方、下流の
2.5.3B / 2.7.3 / 4_note_traces は $\\hat\\imath_A$ ノード順の **ASCII キー**
（pD/D/S/A/pA、`two_lines.json` 由来）で引く。この食い違いのため、2.5.3B は
同梱 JSON をそのまま読むと `KeyError: 'pD'` で落ちていた。

対策として JSON の読み込み・キー正規化をこのモジュール1本に集約する。
どちらのキー体系で書かれた JSON も ASCII キーへ揃えて返すので、2.4.3 の出力形式
（＝同梱済みの成果物）を変えずに済み、旧版の ASCII キー JSON もそのまま通る。

softplus 曲線の式そのものは各 notebook 側に残してある（本文の再現物として、
読者がその場で式を確認できるようにするため）。ここで一本化するのは
「どのファイルをどのキーで引くか」だけ。
"""

from __future__ import annotations

import json
from pathlib import Path

# $\hat\imath_A$ = -1, -0.5, 0, +0.5, +1 に対応するクラスキー（two_lines.json の語彙）
ASD_KEYS: list[str] = ["pD", "D", "S", "A", "pA"]

# 2.4.3 の表示用日本語クラス名 → ASCII キー
# （fit_softplus.SHARPNESS_TO_ANNOTATION_KEY の逆向きではなく同じ対応表）
JP_TO_ASD: dict[str, str] = {
    "極鈍": "pD",
    "鈍": "D",
    "普": "S",
    "鋭": "A",
    "極鋭": "pA",
}


def normalize_class_keys(fits: dict) -> dict:
    """クラス名キーを ASCII（pD/D/S/A/pA）へ揃える。ASCII キーはそのまま通す。"""
    return {JP_TO_ASD.get(k, k): v for k, v in fits.items()}


def load_softplus_fits(path: Path | str, *, require_all: bool = True) -> dict:
    """2.4.3 の `softplus_fits.json` を読み、ASCII キーの dict で返す。

    Parameters
    ----------
    path : 2.4.3 の `output/softplus_fits.json`
    require_all : True なら 5 クラス全てが揃っていることを検査する
    """
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    fits = normalize_class_keys(raw)
    if require_all:
        missing = [k for k in ASD_KEYS if k not in fits]
        if missing:
            raise KeyError(
                f"{p} にクラス {missing} が無い（keys={list(raw)}）。"
                " 2.4.3 attack_templates_softplus.ipynb を実行し直すこと"
            )
    return fits
