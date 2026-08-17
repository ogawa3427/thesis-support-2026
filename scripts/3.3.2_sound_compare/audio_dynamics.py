"""3.3 の4条件録音（`data/audio/`）の音量包絡ダイナミクスを測る。

本文 3.3.2「アタック思念ベクトルの印象への関与」で提示する数値を出す。主観評価は
行っていないため、条件間の差が「音量の振る舞いとして出ているか」だけを包絡から定量化する。

この録音は暗騒音が約 −49 dBFS と高く、素の RMS 包絡をそのまま percentile に掛けると
**静かな条件ほど暗騒音に持ち上げられて起伏が過小に出る**。そのため

1. 最も静かなフレーム群から暗騒音の電力を推定し、
2. 各フレームの電力から暗騒音の電力を引いてから dB にする（`subtract_noise`）
3. ピークと暗騒音の差（headroom）を併記し、そもそも何 dB まで測れる録音なのかを明示する

という手順を踏む。条件によっては headroom 自体が小さく、起伏の値に意味が無い
（本文でもその条件は数値を根拠に使っていない）。

同一の録音系で録れているかは、最静フレームのスペクトル（＝暗騒音の色）のコサイン類似度で
確認する。同一系なら 0.9 前後、別系なら 0.2 程度になる。

    python audio_dynamics.py
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

# 本文の条件記号 → data/audio/ のファイル名
CONDITIONS = {
    "A": ("人間演奏", "01_human_performance.wav"),
    "B": ("本システム全適用", "02_full_system.wav"),
    "C": ("思念ベクトル固定", "03_center_fixed_intention0.wav"),
    "D": ("NoteOn/Off のみ", "04_onoff_only.wav"),
}
PLOT_LABELS = {
    "A": "Human violin (reference)",
    "B": "Full system",
    "C": "Fixed intention vector",
    "D": "NoteOn/Off only",
}

FRAME_MS = 10.0
# 窓長依存が無いことを確認するために回す窓長
FRAME_MS_SWEEP = (10.0, 20.0, 50.0, 100.0)
# 暗騒音の推定に使う下位フレームの割合
NOISE_QUANTILE = 0.05
# 暗騒音電力のこの倍数を超えたフレームだけを統計に使う（3 倍 ≒ +4.8 dB）
SNR_GATE = 3.0
PLOT_FLOOR_DB = -40.0


def frame_power(path: Path, frame_ms: float) -> tuple[np.ndarray, int]:
    """非重複窓のフレーム電力と標本化周波数。多チャンネルはモノラルに畳む。"""
    x, sr = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = int(sr * frame_ms / 1000.0)
    m = len(x) // n
    return (x[: m * n].reshape(m, n) ** 2).mean(axis=1), sr


def peak_normalized_envelope(path: Path, frame_ms: float = FRAME_MS) -> tuple[np.ndarray, np.ndarray]:
    """RMS 包絡をファイル内ピーク=0 dBへ正規化し、時刻とともに返す。"""
    power, _ = frame_power(path, frame_ms)
    db = 10.0 * np.log10(np.maximum(power, 1e-12))
    relative_db = db - db.max()
    time_s = (np.arange(len(relative_db)) + 0.5) * frame_ms / 1000.0
    return time_s, relative_db


def plot_peak_normalized_envelopes(audio_dir: Path, out_dir: Path) -> None:
    """4条件のピーク正規化 RMS 包絡を、共通の時間・dB軸で4段に並べる。"""
    fig, axes = plt.subplots(
        len(CONDITIONS),
        1,
        figsize=(10.0, 7.2),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    max_duration = 0.0

    for ax, (key, (_, filename)) in zip(axes, CONDITIONS.items()):
        time_s, relative_db = peak_normalized_envelope(audio_dir / filename)
        max_duration = max(max_duration, float(time_s[-1]))
        ax.plot(time_s, relative_db, color="#355C7D", linewidth=0.8)
        ax.axhline(0.0, color="#888888", linewidth=0.6, linestyle="--")
        ax.set_ylim(PLOT_FLOOR_DB, 2.0)
        ax.set_ylabel("Level [dB]")
        ax.text(
            0.01,
            0.08,
            f"{key}: {PLOT_LABELS[key]}",
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
        )
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)

    axes[0].set_title(f"Peak-normalized {FRAME_MS:g} ms RMS envelopes")
    axes[-1].set_xlabel("Time [s]")
    axes[-1].set_xlim(0.0, max_duration)
    fig.suptitle("Each recording is normalized independently to 0 dB at its maximum", fontsize=10)

    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"peak_normalized_envelopes.{suffix}", dpi=180)
    thesis_figures = out_dir.parents[3] / "writing" / "figures"
    if thesis_figures.is_dir():
        fig.savefig(thesis_figures / "peak_normalized_envelopes.pdf")
    plt.close(fig)


def noise_power(power: np.ndarray) -> float:
    """最も静かな下位フレームの中央値を暗騒音の電力とみなす。"""
    k = max(3, int(len(power) * NOISE_QUANTILE))
    return float(np.median(np.sort(power)[:k]))


def spread(power: np.ndarray, subtract_noise: bool = True) -> dict:
    """暗騒音を引いた上での包絡の広がり（P90−P10 と IQR、単位 dB）。"""
    pn = noise_power(power)
    keep = power > pn * SNR_GATE
    sig = power - pn if subtract_noise else power
    db = 10.0 * np.log10(np.maximum(sig[keep], pn * 1e-3))
    q = np.percentile(db, [10, 25, 75, 90])
    return {
        "p90_p10_db": round(float(q[3] - q[0]), 1),
        "iqr_db": round(float(q[2] - q[1]), 1),
        "kept_ratio": round(float(keep.mean()), 2),
    }


def noise_spectrum(path: Path, n: int = 1024) -> np.ndarray:
    """最静フレーム群の平均振幅スペクトル。録音系の同一性を見るために使う。"""
    x, sr = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    m = len(x) // n
    frames = x[: m * n].reshape(m, n)
    quiet = np.argsort((frames**2).mean(axis=1))[: max(3, int(m * NOISE_QUANTILE))]
    return np.abs(np.fft.rfft(frames[quiet] * np.hanning(n), axis=1)).mean(axis=0)


def analyse(path: Path) -> dict:
    power, _ = frame_power(path, FRAME_MS)
    pn = noise_power(power)
    floor_db = 10.0 * np.log10(pn)
    peak_db = 10.0 * np.log10(power.max())
    return {
        "duration_s": round(len(power) * FRAME_MS / 1000.0, 2),
        "noise_floor_dbfs": round(float(floor_db), 1),
        "peak_dbfs": round(float(peak_db), 1),
        "headroom_db": round(float(peak_db - floor_db), 1),
        **spread(power),
        "p90_p10_by_frame_ms": {
            str(int(ms)): spread(frame_power(path, ms)[0])["p90_p10_db"] for ms in FRAME_MS_SWEEP
        },
    }


def main() -> None:
    here = Path(__file__).resolve().parent
    audio_dir = here.parents[1] / "data" / "audio"
    out_dir = here / "output"
    out_dir.mkdir(exist_ok=True)

    plot_peak_normalized_envelopes(audio_dir, out_dir)

    result = {"conditions": {}, "noise_spectrum_cosine": {}}
    for key, (label, name) in CONDITIONS.items():
        result["conditions"][key] = {"label": label, "file": name, **analyse(audio_dir / name)}

    spec = {k: noise_spectrum(audio_dir / v[1]) for k, v in CONDITIONS.items()}
    for a, b in combinations(CONDITIONS, 2):
        cos = float(spec[a] @ spec[b] / np.linalg.norm(spec[a]) / np.linalg.norm(spec[b]))
        result["noise_spectrum_cosine"][f"{a}-{b}"] = round(cos, 3)

    json.dump(result, open(out_dir / "audio_dynamics.json", "w"), ensure_ascii=False, indent=2)

    print(f"{'条件':<4}{'長さ[s]':>8}{'暗騒音':>8}{'ピーク':>8}{'余裕':>7}{'P90-P10':>9}{'IQR':>7}{'採用率':>8}")
    for key, r in result["conditions"].items():
        print(
            f"{key:<4}{r['duration_s']:>8.2f}{r['noise_floor_dbfs']:>8.1f}{r['peak_dbfs']:>8.1f}"
            f"{r['headroom_db']:>7.1f}{r['p90_p10_db']:>9.1f}{r['iqr_db']:>7.1f}"
            f"{r['kept_ratio'] * 100:>7.0f}%"
        )
    print("\n窓長 10/20/50/100 ms での P90-P10:")
    for key, r in result["conditions"].items():
        print(f"  {key}: " + "  ".join(f"{v:.1f}" for v in r["p90_p10_by_frame_ms"].values()))
    print("\n暗騒音スペクトルのコサイン類似度（同一録音系なら高い）:")
    for pair, cos in result["noise_spectrum_cosine"].items():
        print(f"  {pair}: {cos:.3f}")


if __name__ == "__main__":
    main()
