"""3.3 聴取実験（2AFC）の集計プリミティブ。

`scripts/3.3_experiment/listening_2afc.ipynb` から import して使う。
notebook 側に検定の実装を散らかさないよう、正確二項検定・κ・音高別クロス集計を
ここに集約する。scipy を要求しないよう二項検定は `math.comb` で自前実装する。
"""

from __future__ import annotations

import json
from collections import defaultdict
from math import comb
from pathlib import Path

# 刺激の音高。低い順に並べる（本文の図・表もこの順で出す）
PITCH_ORDER = ["G4", "B4", "D5", "A5", "E6"]

# MIDI ノートナンバー（C4 = 60）。回答ログには音名しか入っていないためここで持つ。
# G4/D5/A5/E6 は開放弦にあたり完全五度（7 半音）ずつ離れ、B4 のみその間に入る。
# 音高効果を見る図の横軸は等間隔インデックスではなくこの値（= 半音距離）を使う。
PITCH_MIDI = {"G4": 67, "B4": 71, "D5": 74, "A5": 81, "E6": 88}

# ラベルと手書き図形の対応（`writing/figures/soundimage.jpg`）。
# 図形は「演奏のイメージ」であって鋭/鈍という語ではない（本文 3.3 の設計意図）。
#   ban  = 鋭 = 丸い図形   = 最初からガンガン音が出ているイメージ（manifest id `a*`）
#   nyon = 鈍 = 尖った図形 = ニューーンと音が大きくなるイメージ（manifest id `d*`）
# 実験実装時の暫定名は bouba/kiki だったが、語の一般的な連想（bouba=丸い/kiki=尖った）と
# 本実験の図形の対応が逆で紛らわしいため、公開版・本文とも nyon/ban を正典とする
# （置換は私有側 `projects/boubaKiki/export_public.py` で実施）。
LABELS = ("nyon", "ban")

# 図・表の見出しに使う表示名
LABEL_JA = {"nyon": "ニョーン", "ban": "バーン"}
LABEL_SHAPE = {"nyon": "尖った図形", "ban": "丸い図形"}


def binom_p_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """正確二項検定（両側）。観測確率以下の全ての結果の確率を足し上げる。"""
    probs = [comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(n + 1)]
    return sum(pr for pr in probs if pr <= probs[k] + 1e-12)


def load_results(results_dir: Path) -> list[dict]:
    """`results/exp{1,2}_S{n}.json` を全て読んで 1 試行 1 レコードの平坦なリストにする。"""
    rows: list[dict] = []
    for path in sorted(Path(results_dir).glob("exp*_S*.json")):
        doc = json.load(open(path, encoding="utf-8"))
        for trial in doc["results"]:
            rows.append({**trial, "subject": doc["subjectId"], "exp": doc["experiment"]})
    if not rows:
        raise FileNotFoundError(f"回答ログが見つからない: {results_dir}")
    return rows


def accuracy(rows: list[dict]) -> tuple[int, int, float]:
    """(正答数, 試行数, 両側 p) を返す。偶然水準は 2AFC なので 0.5。"""
    n = len(rows)
    k = sum(bool(r["correct"]) for r in rows)
    return k, n, binom_p_two_sided(k, n)


def by_pitch(rows: list[dict], key: str = "correct") -> dict[str, tuple[int, int]]:
    """音高ごとに (該当数, 試行数)。key='correct' なら正答率、'nyon' なら nyon 回答率。"""
    out: dict[str, tuple[int, int]] = {}
    for pitch in PITCH_ORDER:
        sub = [r for r in rows if r["noteName"] == pitch]
        if not sub:
            continue
        if key == "correct":
            k = sum(bool(r["correct"]) for r in sub)
        else:
            k = sum(r["answer"] == key for r in sub)
        out[pitch] = (k, len(sub))
    return out


def confusion(rows: list[dict]) -> dict[str, dict[str, int]]:
    """正解ラベル（行）× 回答（列）の 2x2。`{gt: {answer: 件数}}`。

    正答率だけでは「どちらか一方の図形に偏って答えた結果たまたま 50 %」なのか
    「正解と無関係」なのかが区別できないので、本文にはこちらを載せる。
    """
    mat = {gt: {ans: 0 for ans in LABELS} for gt in LABELS}
    for r in rows:
        mat[r["groundTruth"]][r["answer"]] += 1
    return mat


def confusion_latex(mat: dict[str, dict[str, int]]) -> str:
    """`confusion()` の結果を main.tex の表スタイル（booktabs 無し）の tabular にする。

    貼り先の `writing/main.tex` は `\\hline` 罫線のみで multirow / subcaption を
    読み込んでいないため、それらに依存しない素の tabular を出す。
    """
    n = sum(v for row in mat.values() for v in row.values())
    k = sum(mat[c][c] for c in LABELS)
    head = " & ".join(LABEL_JA[c] for c in LABELS)
    lines = [
        r"\begin{tabular}{lccc}",
        r"  \hline",
        rf"  正解 $\backslash$ 回答 & {head} & 計 \\",
        r"  \hline",
    ]
    for gt in LABELS:
        cells = [mat[gt][ans] for ans in LABELS]
        lines.append(f"  {LABEL_JA[gt]} & " + " & ".join(map(str, cells)) + rf" & {sum(cells)} \\")
    totals = [sum(mat[gt][ans] for gt in LABELS) for ans in LABELS]
    lines += [
        r"  \hline",
        "  計 & " + " & ".join(map(str, totals)) + rf" & {n} \\",
        r"  \hline",
        r"\end{tabular}",
        rf"\par\smallskip 正答 ${k}/{n} = {k / n * 100:.1f}\,\%$"
        rf"（$p = {binom_p_two_sided(k, n):.3f}$）",
    ]
    return "\n".join(lines)


def cohen_kappa(rows: list[dict]) -> dict:
    """同一刺激 id に対する被験者間一致（2 名前提）。

    偶然一致 pe は各被験者の nyon 回答率から算出する。被験者ごとに回答の偏りが
    大きいので、素の一致率ではなく κ で見ないと過大評価になる。
    """
    per_item: dict[str, dict[str, str]] = defaultdict(dict)
    for r in rows:
        per_item[r["id"]][r["subject"]] = r["answer"]
    shared = {i: v for i, v in per_item.items() if len(v) == 2}
    if not shared:
        raise ValueError("2 名分そろった刺激が無い")

    subjects = sorted({s for v in shared.values() for s in v})
    n = len(shared)
    p_nyon = {s: sum(v[s] == "nyon" for v in shared.values()) / n for s in subjects}
    a, b = subjects
    pe = p_nyon[a] * p_nyon[b] + (1 - p_nyon[a]) * (1 - p_nyon[b])
    agree = sum(len(set(v.values())) == 1 for v in shared.values())
    po = agree / n
    return {
        "n_items": n,
        "agree": agree,
        "po": po,
        "pe": pe,
        "kappa": (po - pe) / (1 - pe),
        "p": binom_p_two_sided(agree, n, pe),
        "p_nyon": p_nyon,
    }
