#!/usr/bin/env python3
"""2.4.3: クラス別コム重ね図（メンバー曲線を薄く重ね、クラス平均を濃く描く）。

極鈍/鈍/普/鋭/極鋭 の5クラスそれぞれについて、採用された個々の音量カーブ（真onset整列・
onsetでdB=0）を細い薄線で重ね描きし、その上にクラス平均を太い濃線で描く。
太線（平均）が、ばらつく細線（個々の実演奏）を代表できているかを目視確認するための図。

収集ロジックは build_class_means.py の collect_class_curves を共有する。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]

from build_class_means import SHARPNESS_LABELS, collect_class_curves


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


HERE = Path(__file__).resolve().parent

# クラスごとの色（2.4.3 の SHARPNESS_OVERLAY_COLORS と統一: 緑→ライム→青→橙→赤）
CLASS_COLORS = {
    "極鈍": "#22c55e",
    "鈍": "#84cc16",
    "普": "#2563eb",
    "鋭": "#f97316",
    "極鋭": "#e63946",
}


def plot_class_comb_overlay(*, out_dir: Path | None = None) -> Path:
    out_dir = (out_dir or HERE / "output").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets, t_common, member_counts, _ = collect_class_curves(merge_machines=True)

    fig, axes = plt.subplots(
        1, len(SHARPNESS_LABELS), figsize=(20, 4.2), sharex=True, sharey=True
    )

    for ax, cls in zip(axes, SHARPNESS_LABELS):
        color = CLASS_COLORS[cls]
        members = buckets.get(cls, [])

        for y in members:
            if np.any(np.isfinite(y)):
                ax.plot(t_common, y, color=color, lw=0.4, alpha=0.15, zorder=1)

        if members:
            stack = np.stack(members, axis=0)
            mean_y = np.nanmean(stack, axis=0)
            ax.plot(
                t_common, mean_y, color=color, lw=2.6, alpha=0.98, zorder=3,
                label=f"class mean (n={member_counts.get(cls, 0)})",
            )

        ax.axvline(0, color="gray", lw=0.6, ls=":")
        ax.axhline(0, color="gray", lw=0.6, ls=":")
        ax.set_title(cls)
        ax.set_xlabel("time from onset [ms]")
        ax.grid(True, alpha=0.2)
        ax.legend(loc="lower right", fontsize=8)

    axes[0].set_ylabel("dB (onset=0)")
    fig.suptitle(
        "Per-class attack curves: faint = individual notes, bold = class mean "
        "(true-onset aligned)"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    out_png = out_dir / "class_comb_overlay.png"
    fig.savefig(out_png, dpi=150)
    _publish_to_thesis(out_png)
    plt.close(fig)
    print(f"Wrote {out_png}")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    plot_class_comb_overlay(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
