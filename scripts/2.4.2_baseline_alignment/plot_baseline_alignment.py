#!/usr/bin/env python3
"""2.4.2: 基準値の設定 — 整列前後の比較図。

コーム交点基準（2.4.1の出力そのまま）と、真onset整列・onsetでdB=0に
再正規化した後（本節の処理結果）を並べて描き、基準の置き直しの効果を示す。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from baseline_alignment import collect_baseline_aligned

HERE = Path(__file__).resolve().parent
N_SAMPLE = 24
SEED = 0


def plot_baseline_alignment(*, out_dir: Path | None = None) -> Path:
    out_dir = (out_dir or HERE / "output").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    entries, _t_common, stats = collect_baseline_aligned()
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(entries), size=min(N_SAMPLE, len(entries)), replace=False)
    sample = [entries[i] for i in idx]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    ax = axes[0]
    for e in sample:
        ax.plot(e["t_raw"], e["y_raw"], color="#4ade80", lw=0.6, alpha=0.5)
    ax.axvline(0, color="gray", lw=0.8, ls=":")
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_title("整列前（コーム交点 t=0 基準, n={})".format(len(sample)))
    ax.set_xlabel("time [ms] (comb crossing = 0)")
    ax.set_ylabel("dB (comb crossing = 0)")
    ax.grid(True, alpha=0.2)

    ax = axes[1]
    for e in sample:
        ax.plot(e["t_aligned"], e["y_aligned"], color="#fb923c", lw=0.6, alpha=0.5)
    ax.axvline(0, color="gray", lw=0.8, ls=":")
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_title("整列後（真onset t=0 基準, n={})".format(len(sample)))
    ax.set_xlabel("time [ms] (true onset = 0)")
    ax.grid(True, alpha=0.2)

    fig.suptitle(
        f"基準値の設定: 整列前後の比較（採用 {stats['use']} / 除外 {stats['skip']} / "
        f"未annotation {stats['no_annotation']}、全 {stats['total']} 遷移）"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out_png = out_dir / "baseline_alignment_before_after.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_png}")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    plot_baseline_alignment(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
