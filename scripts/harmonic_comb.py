"""harmonic_comb — STFTコーム包絡（2.4.1節の音量波形抽出）だけを切り出したモジュール。

`projects/realData/myScripts/harmonic_loudness.py` から、遷移テンプレート抽出に必要な
「基本周波数の整数倍を中心とした帯域を抜き出して dB 包絡線を得る」処理だけを移植したもの。
CQT/Goertzel/アタック検出など本節で使わない部分は除いてある。

包絡線の作り方（本文 2.4 節）:
  1. STFT で周波数領域へ変換
  2. 各倍音 k·f0 (k=1..8) を中心にガウシアンのソフトマスク（半値幅 = ±3%, 最小 ±5Hz）を掛ける
  3. ISTFT で時間領域へ戻す（当該音高の倍音だけが残る）
  4. ヒルベルト変換で瞬時振幅 → 15Hz LPF → 20*log10 で dB 包絡線

soundfile には依存しない（numpy / scipy のみ）。生波形 `y` は呼び出し側で読み込む。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, istft, stft

EPS = 1e-12
HILBERT_LPF_HZ = 15.0  # 包絡フォロワ: 10〜20Hz 以上のリップルを抑える
N_HARMONICS_DEFAULT = 8
BANDWIDTH_RATIO = 0.03  # 中心周波数の ±3%（最小 ±5Hz）を帯域幅とする
MIN_BAND_HZ = 5.0
COMB_N_FFT = 4096
COMB_HOP = 512  # ≈10.7 ms at 48 kHz


def harmonic_frequencies(f0_hz: float, sr: int, n_harm: int = N_HARMONICS_DEFAULT) -> np.ndarray:
    """k·f0 (k=1..n_harm) のうちナイキストに近すぎないものだけ返す。"""
    nyq = sr * 0.5
    freqs = []
    for k in range(1, n_harm + 1):
        f = k * f0_hz
        if f >= nyq * 0.98:
            break
        freqs.append(f)
    return np.array(freqs, dtype=np.float64)


def _lowpass_envelope(env: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """|hilbert(y)| に 4次バターワース LPF。短すぎる区間は移動平均でフォールバック。"""
    if cutoff_hz <= 0 or len(env) < 4:
        return env
    nyq = sr * 0.5
    wn = min(cutoff_hz / nyq, 0.99)
    if wn < 1e-6:
        return env
    b, a = butter(4, wn, btype="low")
    padlen = 3 * (max(len(a), len(b)) - 1)
    env = np.asarray(env, dtype=np.float64)
    if len(env) <= padlen:
        win = max(1, int(round(0.5 * sr / cutoff_hz)))
        if win <= 1:
            return env
        kernel = np.ones(win, dtype=np.float64) / win
        return np.convolve(env, kernel, mode="same")
    return filtfilt(b, a, env)


def envelope_hilbert_linear(y: np.ndarray, sr: int, *, lpf_hz: float = HILBERT_LPF_HZ) -> np.ndarray:
    """瞬時振幅 |hilbert(y)| + LPF（既定 15Hz）。"""
    env = np.abs(hilbert(y))
    if lpf_hz > 0:
        env = _lowpass_envelope(env, sr, lpf_hz)
    return env.astype(np.float64, copy=False)


def envelope_hilbert_db(y: np.ndarray, sr: int, *, lpf_hz: float = HILBERT_LPF_HZ) -> np.ndarray:
    env = envelope_hilbert_linear(y, sr, lpf_hz=lpf_hz)
    return 20.0 * np.log10(np.maximum(env, EPS))


def stft_comb_reconstruct(
    y: np.ndarray,
    sr: int,
    f0_hz: float,
    n_harm: int = N_HARMONICS_DEFAULT,
    *,
    bandwidth_ratio: float = BANDWIDTH_RATIO,
    min_bw_hz: float = MIN_BAND_HZ,
    n_fft: int = COMB_N_FFT,
    hop: int = COMB_HOP,
) -> np.ndarray:
    """STFT 領域でガウシアンのコームマスク → ISTFT。当該 f0 の倍音だけを残した波形を返す。

    周波数マスクは各 k·f0 を中心とするガウシアンの和（sigma = 半帯域幅、[0,1] にクリップ）。
    矩形窓の代わりにソフトマスクを使うことで ISTFT のリンギングを避ける。
    boundary='zeros' でサンプル0を合成窓が覆い、boundary=None が作る先頭ゼロ詰めを防ぐ。
    """
    harm = harmonic_frequencies(f0_hz, sr, n_harm)
    if len(harm) == 0:
        return np.zeros(len(y), dtype=np.float64)

    noverlap = n_fft - hop
    freqs, _times, Zxx = stft(
        y, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap,
        boundary="zeros", padded=True,
    )

    # ガウシアンのソフトマスク: sigma = 半帯域幅 → −6dB 点が帯域端に来る
    mask = np.zeros(len(freqs), dtype=np.float64)
    for hf in harm:
        bw = max(min_bw_hz, bandwidth_ratio * hf)
        sigma = bw * 0.5
        mask += np.exp(-0.5 * ((freqs - hf) / sigma) ** 2)
    mask = np.minimum(mask, 1.0)

    Zxx_masked = Zxx * mask[:, np.newaxis]
    _, y_harm = istft(
        Zxx_masked, fs=sr, window="hann", nperseg=n_fft, noverlap=noverlap, boundary=True,
    )
    n = len(y)
    if len(y_harm) >= n:
        y_harm = y_harm[:n]
    else:
        y_harm = np.pad(y_harm, (0, n - len(y_harm)))
    return y_harm.astype(np.float64)


def stft_comb_envelope_db(
    y: np.ndarray,
    sr: int,
    f0_hz: float,
    n_harm: int = N_HARMONICS_DEFAULT,
    *,
    lpf_hz: float = HILBERT_LPF_HZ,
    bandwidth_ratio: float = BANDWIDTH_RATIO,
    min_bw_hz: float = MIN_BAND_HZ,
    n_fft: int = COMB_N_FFT,
    hop: int = COMB_HOP,
) -> np.ndarray:
    """STFT コーム再構成波形のヒルベルト包絡（dB）。本節の音量包絡線。"""
    y_harm = stft_comb_reconstruct(
        y, sr, f0_hz, n_harm,
        bandwidth_ratio=bandwidth_ratio, min_bw_hz=min_bw_hz, n_fft=n_fft, hop=hop,
    )
    env = np.abs(hilbert(y_harm))
    if lpf_hz > 0:
        env = _lowpass_envelope(env, sr, lpf_hz)
    return 20.0 * np.log10(np.maximum(env, EPS))
