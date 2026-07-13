#!/usr/bin/env python3
"""2.4.3: 5クラス平均カーブの重ね書き（極鈍→極鋭 を1軸に重ねる「5本重ね」図）。

`output/class_means.json`（build_class_means.py が生成する5クラス平均、01+11統合）を読み、
極鈍/鈍/普/鋭/極鋭 の平均アタック曲線を1つの軸に色分けして重ねる。クラス間で立ち上がりの鋭さが
段階的に変化する様子を一目で比較するための図。元は projects/dataAnalysis の 52A softplus
overlay（plot_52A_softplus_overlay）に対応する、平均カーブ版。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def _publish_to_thesis(fig_path):
    """writing/figures があれば本文の図を直接更新（公開版クローンでは自動スキップ）。"""
    from pathlib import Path
    import shutil
    p = Path(fig_path)
    figdir = next((b / 'writing' / 'figures' for b in p.resolve().parents
                   if (b / 'writing' / 'figures').is_dir()), None)
    if figdir is not None:
        shutil.copy2(p, figdir / p.name)
        print(f'thesis figure updated -> {figdir / p.name}')


plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]

HERE = Path(__file__).resolve().parent

# 左(鈍)→右(鋭)の正典順。
SHARPNESS_LABELS = ["極鈍", "鈍", "普", "鋭", "極鋭"]
# 極鈍 → 極鋭: 緑 / 黄緑 / 青 / オレンジ / 赤（鈍=寒色 → 鋭=暖色の左右進行）
SHARPNESS_OVERLAY_COLORS = ["#22c55e", "#84cc16", "#2563eb", "#f97316", "#e63946"]


def plot_class_means_overlay(
    *, out_dir: Path | None = None, x_hi_ms: float = 500.0
) -> Path:
    out_dir = (out_dir or HERE / "output").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cm_path = out_dir / "class_means.json"
    if not cm_path.is_file():
        import subprocess
        import sys

        subprocess.run([sys.executable, str(HERE / "build_class_means.py")], check=True)
    cm = json.loads(cm_path.read_text(encoding="utf-8"))

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    for cls_name, color in zip(SHARPNESS_LABELS, SHARPNESS_OVERLAY_COLORS):
        cls = cm["classes"].get(cls_name)
        if cls is None:
            continue
        t = np.asarray(cls["time_ms"], dtype=float)
        y = np.asarray([np.nan if v is None else v for v in cls["curr"]], dtype=float)
        ax.plot(t, y, color=color, lw=2.4, label=f"{cls_name} (n={cls['count']})")

    ax.axvline(0, color="#aaa", ls=":", lw=0.9, alpha=0.7)
    ax.axhline(0, color="#aaa", ls=":", lw=0.7, alpha=0.5)
    ax.set_xlim(-150.0, x_hi_ms)
    ax.set_xlabel("time from onset [ms]")
    ax.set_ylabel("dB (onset=0)")
    ax.set_title("Class-mean attack curves overlay (極鈍→極鋭, bow-change 01+11 merged)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    out_png = out_dir / "class_means_overlay.png"
    fig.savefig(out_png, dpi=150)
    _publish_to_thesis(out_png)
    plt.close(fig)
    print(f"Wrote {out_png}")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    plot_class_means_overlay(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
