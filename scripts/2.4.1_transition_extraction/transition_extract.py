"""transition_extract — 生MOSA音源から音符間遷移を切り出し、STFTコーム包絡を作り、採否で絞る。

本文 2.4 節冒頭（アタック形状の生成 — 実現モデル）の前処理を再現する:

  1. 切り出し   : 音高変化を伴うノート遷移（弓の返し有/無の2種）を、後続音オンセット前後で捕捉
  2. 包絡       : 先行音 f0 と後続音 f0 それぞれの STFT コーム包絡（dB）を作り、
                  2音のコーム交点を t=0、そこでの max(prev,curr) を 0dB として正規化
  3. 採否除外   : 全件を目視・聴取で付与した採否（picks.json）のうち adopt だけを残す

出力は遷移ごとの (prev, curr, hilbert) カーブ（256点・共通時間グリッド）と meta。
これを集約したものが同梱 `data/real_violin/cache/collected.npz`。本スクリプトはその生成側。

依存: numpy / scipy / soundfile / matplotlib。生MOSA音源が無い場合は同梱 collected.npz を読めばよい
（notebook 側にフォールバックあり）。共通定数・TransitionRow は `transition_cache_utils` を再利用する。
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# scripts/ を import パスに追加（共有モジュールは親ディレクトリにある）
_SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from harmonic_comb import envelope_hilbert_db, stft_comb_envelope_db  # noqa: E402
from transition_cache_utils import (  # noqa: E402
    CAPTURE_POST_S,
    CAPTURE_PRE_S,
    SR,
    TEMPLATE_LEN,
    TRANSITION_POST_S,
    TRANSITION_PRE_S,
    TransitionRow,
    load_picks_json,
    transition_pick_key,
    transition_time_grid,
)

PITCH_CHANGE_SEMITONES = 0.5
DB_FLOOR = -80.0
ALIGN_ONSET_TOL_S = 0.05

TIME_GRID = transition_time_grid()


# --------------------------------------------------------------------------- #
# manifest / 音源 / align の読み込み
# --------------------------------------------------------------------------- #

def hz_to_midi(f0_hz: float) -> float:
    if f0_hz <= 0:
        return float("nan")
    return 69.0 + 12.0 * math.log2(f0_hz / 440.0)


def load_manifest(path: Path) -> list[dict]:
    """1テイク分の note manifest（onset/f0/bow_dir 付き）を読む。"""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["index"] = int(r["index"])
        r["onset_s"] = float(r["onset_s"])
        r["f0_hz"] = float(r["f0_hz"])
        if "duration_s" in r:
            r["duration_s"] = float(r["duration_s"])
        if "end_s" in r:
            r["end_s"] = float(r["end_s"])
        elif "offset_s" in r:
            r["end_s"] = float(r["offset_s"])
        else:
            r["end_s"] = r["onset_s"] + r["duration_s"]
        r["midi"] = float(r["midi"]) if "midi" in r and r["midi"] else hz_to_midi(r["f0_hz"])
    return sorted(rows, key=lambda x: x["index"])


def resolve_audio_wav(source_stem: str, mosa_raw_root: Path) -> Path | None:
    """`<stem>_audio.wav` を生MOSAツリーから探す。"""
    hits = list(mosa_raw_root.rglob(f"{source_stem}_audio.wav"))
    return hits[0] if hits else None


def resolve_align_notetime_csv(source_stem: str, mosa_raw_root: Path) -> Path | None:
    hits = list(mosa_raw_root.rglob(f"{source_stem}_align_notetime.csv"))
    return hits[0] if hits else None


def load_align_score_meta(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["onset"] = float(r["onset"])
        r["offset"] = float(r["offset"])
        r["score_position"] = float(r["score_position"])
        r["midi_number"] = int(r["midi_number"])
    return rows


# --------------------------------------------------------------------------- #
# ラベリング（音高変化・弓の返し）と和音（ポリフォニー）除外
# --------------------------------------------------------------------------- #

def label_pitch_change(prev: dict, curr: dict) -> bool:
    return abs(curr["midi"] - prev["midi"]) >= PITCH_CHANGE_SEMITONES


def label_bow_change_mosa(prev: dict, curr: dict) -> bool | None:
    """MOSA の bow_dir GT から弓の返し有無。どちらか unknown ならこの遷移は捨てる（None）。"""
    b0 = prev.get("bow_dir", "")
    b1 = curr.get("bow_dir", "")
    if not b0 or not b1 or b0 == "unknown" or b1 == "unknown":
        return None
    return b0 != b1


def match_manifest_to_align(manifest_row: dict, align_rows: list[dict]) -> dict | None:
    onset = manifest_row["onset_s"]
    midi = int(round(manifest_row["midi"]))
    best: dict | None = None
    best_dt = ALIGN_ONSET_TOL_S
    for row in align_rows:
        dt = abs(row["onset"] - onset)
        if row["midi_number"] == midi and dt < best_dt:
            best_dt = dt
            best = row
    return best


def _active_note_count_at(notes: list[dict], t: float) -> int:
    return sum(1 for n in notes if n["onset_s"] <= t < n["end_s"])


def transition_has_score_polyphony(
    notes: list[dict], align_rows: list[dict], pair_index: int,
) -> bool:
    """スコア/MIDI が和音（同一 score_position の別音高、または3声以上）を示す遷移を除外。"""
    prev = notes[pair_index - 1]
    curr = notes[pair_index]
    prev_a = match_manifest_to_align(prev, align_rows)
    curr_a = match_manifest_to_align(curr, align_rows)

    if (
        prev_a is not None and curr_a is not None
        and prev_a["score_position"] == curr_a["score_position"]
        and prev_a["midi_number"] != curr_a["midi_number"]
    ):
        return True

    if _active_note_count_at(notes, curr["onset_s"]) >= 3:
        return True

    for anchor, anchor_a in ((prev, prev_a), (curr, curr_a)):
        if anchor_a is None:
            continue
        for n in notes:
            if n is prev or n is curr:
                continue
            other_a = match_manifest_to_align(n, align_rows)
            if other_a is None or other_a["score_position"] != anchor_a["score_position"]:
                continue
            if n["onset_s"] < anchor["end_s"] and anchor["onset_s"] < n["end_s"]:
                return True
    return False


# --------------------------------------------------------------------------- #
# 切り出し窓・コーム包絡・交点・正規化
# --------------------------------------------------------------------------- #

def _transition_segment(
    y: np.ndarray, sr: int, onset_s: float,
    *, pre_s: float = CAPTURE_PRE_S, post_s: float = CAPTURE_POST_S,
) -> tuple[np.ndarray, float] | None:
    t0 = onset_s - pre_s
    t1 = onset_s + post_s
    i0 = max(0, int(t0 * sr))
    i1 = min(len(y), int(t1 * sr))
    seg = y[i0:i1]
    if len(seg) < 32:
        return None
    return seg, t0


def _times_rel(seg_len: int, sr: int, t0: float, onset_s: float) -> np.ndarray:
    return (np.arange(seg_len, dtype=np.float64) / sr) + t0 - onset_s


def _comb_on_transition_window(
    y: np.ndarray, sr: int, onset_s: float, f0_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """捕捉窓上の STFT コーム包絡。時刻は後続音オンセット基準。"""
    hit = _transition_segment(y, sr, onset_s)
    if hit is None or f0_hz <= 0:
        return np.array([]), np.array([])
    seg, t0 = hit
    env_db = np.maximum(stft_comb_envelope_db(seg, sr, f0_hz), DB_FLOOR)
    return _times_rel(len(env_db), sr, t0, onset_s), env_db


def _hilbert_on_transition_window(
    y: np.ndarray, sr: int, onset_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """全帯域 |hilbert(y)| dB（LPFなし）、同じ窓。"""
    hit = _transition_segment(y, sr, onset_s)
    if hit is None:
        return np.array([]), np.array([])
    seg, t0 = hit
    env_db = np.maximum(envelope_hilbert_db(seg, sr, lpf_hz=0.0), DB_FLOOR)
    return _times_rel(len(env_db), sr, t0, onset_s), env_db


def _align_to_times(times_ref: np.ndarray, times: np.ndarray, env: np.ndarray) -> np.ndarray:
    if len(times) == len(times_ref) and np.allclose(times, times_ref, rtol=0, atol=1e-9):
        return env
    return np.interp(times_ref, times, env, left=np.nan, right=np.nan)


def _comb_crossing_time(
    times: np.ndarray, prev_db: np.ndarray, curr_db: np.ndarray, *, ref_t: float = 0.0,
) -> float:
    """先行/後続コームの交点のうち ref_t（オンセット）に最も近いもの。無ければ ref_t。"""
    n = min(len(times), len(prev_db), len(curr_db))
    if n < 2:
        return ref_t
    t = times[:n].astype(np.float64)
    d = (prev_db[:n] - curr_db[:n]).astype(np.float64)
    ok = np.isfinite(t) & np.isfinite(d)
    if ok.sum() < 2:
        return ref_t
    t, d = t[ok], d[ok]

    crossings: list[float] = []
    for i in range(len(d) - 1):
        if d[i] == 0.0:
            crossings.append(float(t[i]))
        elif d[i] * d[i + 1] < 0.0:
            frac = d[i] / (d[i] - d[i + 1])
            crossings.append(float(t[i] + frac * (t[i + 1] - t[i])))
    if not crossings:
        return ref_t
    arr = np.array(crossings, dtype=np.float64)
    return float(arr[np.argmin(np.abs(arr - ref_t))])


def _valley_metrics(times: np.ndarray, env_db: np.ndarray) -> tuple[float, float]:
    """後続コームの谷幅/深さ（交点相対 [-pre, +80ms]、絶対dB）。テンポ3分位に使う。"""
    core = (times >= -TRANSITION_PRE_S) & (times <= 0.08)
    if core.sum() < 5:
        return float("nan"), float("nan")
    env_c = env_db[core]
    t_c = times[core]
    peak_db = float(np.nanmax(env_c))
    vmin = float(np.nanmin(env_c))
    depth = peak_db - vmin
    thresh = peak_db - max(3.0, 0.4 * depth)
    below = env_c < thresh
    width_ms = 0.0 if not np.any(below) else (float(t_c[below][-1]) - float(t_c[below][0])) * 1000.0
    return width_ms, depth


def _resample_to_grid(times: np.ndarray, env_db: np.ndarray, n: int = TEMPLATE_LEN) -> np.ndarray | None:
    if len(times) < 8:
        return None
    grid = TIME_GRID if n == TEMPLATE_LEN else np.linspace(-TRANSITION_PRE_S, TRANSITION_POST_S, n)
    valid = np.isfinite(env_db)
    if valid.sum() < 5:
        return None
    return np.interp(grid, times[valid], env_db[valid]).astype(np.float64)


def _scale_to_peak(y: np.ndarray, peak_db: float) -> np.ndarray:
    return (y - peak_db).astype(np.float32)


def _normalize_comb_joint(prev_db: np.ndarray, curr_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """共通の 0dB = max(prev, curr)。2本を同じ基準で正規化する。"""
    peak_joint = float(max(np.nanmax(prev_db), np.nanmax(curr_db)))
    return _scale_to_peak(prev_db, peak_joint), _scale_to_peak(curr_db, peak_joint)


def extract_transition_curves(
    y: np.ndarray, sr: int, prev: dict, curr: dict,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, float, float]:
    """prev/curr コーム（joint正規化）+ Hilbert を抽出。t=0 = 先行/後続コーム交点。"""
    onset_s = curr["onset_s"]
    times_c, env_c = _comb_on_transition_window(y, sr, onset_s, curr["f0_hz"])
    times_p, env_p = _comb_on_transition_window(y, sr, onset_s, prev["f0_hz"])
    times_h, env_h = _hilbert_on_transition_window(y, sr, onset_s)
    if len(times_c) < 8 or len(times_p) < 8 or len(times_h) < 8:
        return None, None, None, float("nan"), float("nan")

    env_p_on_c = _align_to_times(times_c, times_p, env_p)
    t_cross = _comb_crossing_time(times_c, env_p_on_c, env_c, ref_t=0.0)
    times_rel = times_c - t_cross

    vw_ms, vd_db = _valley_metrics(times_rel, env_c)
    prev_db = _resample_to_grid(times_rel, env_p_on_c)
    curr_db = _resample_to_grid(times_rel, env_c)
    hilb_db = _resample_to_grid(times_h - t_cross, env_h)
    if prev_db is None or curr_db is None or hilb_db is None:
        return None, None, None, float("nan"), float("nan")

    prev_curve, curr_curve = _normalize_comb_joint(prev_db, curr_db)
    hilbert_curve = _scale_to_peak(hilb_db, float(np.nanmax(hilb_db)))
    return prev_curve, curr_curve, hilbert_curve, vw_ms, vd_db


# --------------------------------------------------------------------------- #
# 全テイク走査
# --------------------------------------------------------------------------- #

def discover_manifest_dirs(manifest_root: Path) -> list[Path]:
    """`<manifest_root>/*_notes/manifest.csv` を持つディレクトリを列挙。"""
    dirs = [p.parent for p in sorted(manifest_root.rglob("manifest.csv"))
            if p.parent.name.endswith("_notes")]
    return dirs


def collect_transitions(
    manifest_root: Path,
    mosa_raw_root: Path,
    *,
    source_prefix: str = "output/MOSA",
    verbose: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[TransitionRow], list[float]]:
    """生MOSAから全遷移を切り出して包絡カーブと meta を返す（採否は未適用）。

    source_prefix は pick_key の名前空間で、同梱 collected.npz / picks.json のキーと合わせる
    （例: "output/MOSA/de1_yv10_t1_notes|3"）。
    """
    curves_prev: list[np.ndarray] = []
    curves_curr: list[np.ndarray] = []
    curves_hilbert: list[np.ndarray] = []
    meta_rows: list[TransitionRow] = []
    valley_widths: list[float] = []

    for mdir in discover_manifest_dirs(manifest_root):
        stem = mdir.name[: -len("_notes")]
        audio_path = resolve_audio_wav(stem, mosa_raw_root)
        if audio_path is None:
            if verbose:
                print(f"  [skip] no audio: {mdir.name}")
            continue

        notes = load_manifest(mdir / "manifest.csv")
        align_path = resolve_align_notetime_csv(stem, mosa_raw_root)
        align_rows = load_align_score_meta(align_path) if align_path is not None else []
        if align_path is None and verbose:
            print(f"  [warn] no align_notetime: {mdir.name}", flush=True)

        y, file_sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if file_sr != SR:
            x_old = np.linspace(0, 1, len(y))
            x_new = np.linspace(0, 1, int(len(y) * SR / file_sr))
            y = np.interp(x_new, x_old, y).astype(np.float32)

        source = f"{source_prefix}/{mdir.name}"
        n_added = 0
        for i in range(1, len(notes)):
            prev, curr = notes[i - 1], notes[i]
            if curr["duration_s"] < 0.03 or prev["duration_s"] < 0.03:
                continue
            if transition_has_score_polyphony(notes, align_rows, i):
                continue

            pitch_ch = label_pitch_change(prev, curr)
            bow_ch = label_bow_change_mosa(prev, curr)
            if bow_ch is None:
                continue

            prev_c, curr_c, hilb_c, vw_ms, vd_db = extract_transition_curves(y, SR, prev, curr)
            if prev_c is None or curr_c is None or hilb_c is None or not np.isfinite(vw_ms):
                continue

            curves_prev.append(prev_c)
            curves_curr.append(curr_c)
            curves_hilbert.append(hilb_c)
            valley_widths.append(vw_ms)
            meta_rows.append(
                TransitionRow(
                    source=source,
                    pair_index=i,
                    bow_change=int(bow_ch),
                    pitch_change=int(pitch_ch),
                    tempo_class=-1,
                    class_id=-1,
                    ioi_ms=(curr["onset_s"] - prev["onset_s"]) * 1000.0,
                    valley_width_ms=vw_ms,
                    valley_depth_db=vd_db,
                    gap_s=max(0.0, curr["onset_s"] - prev["end_s"]),
                    curr_duration_s=float(curr["duration_s"]),
                    prev_duration_s=float(prev["duration_s"]),
                )
            )
            n_added += 1
        if verbose:
            print(f"  {source}: {len(notes)} notes -> {n_added} transitions", flush=True)

    return curves_prev, curves_curr, curves_hilbert, meta_rows, valley_widths


# --------------------------------------------------------------------------- #
# 採否除外
# --------------------------------------------------------------------------- #

def filter_transitions_by_picks(
    curves_prev: list[np.ndarray],
    curves_curr: list[np.ndarray],
    curves_hilbert: list[np.ndarray],
    meta_rows: list[TransitionRow],
    valley_widths: list[float],
    picks: dict,
    *,
    decision: str = "adopt",
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[TransitionRow], list[float]]:
    """picks.json で当該 decision（既定 adopt）を持つ遷移だけ残す。不採用/未判定は除外。"""
    keep = [
        i for i, row in enumerate(meta_rows)
        if (picks.get(transition_pick_key(row.source, row.pair_index)) or {}).get("decision") == decision
    ]
    return (
        [curves_prev[i] for i in keep],
        [curves_curr[i] for i in keep],
        [curves_hilbert[i] for i in keep],
        [meta_rows[i] for i in keep],
        [valley_widths[i] for i in keep],
    )


def pick_decision_for(picks: dict, row: TransitionRow) -> str:
    """遷移の採否（adopt / reject / unrated）。図の注記用。"""
    entry = picks.get(transition_pick_key(row.source, row.pair_index))
    dec = (entry or {}).get("decision")
    return dec if dec in ("adopt", "reject") else "unrated"


# --------------------------------------------------------------------------- #
# 図: 遷移1本の二重カーブ
# --------------------------------------------------------------------------- #

def plot_transition_double_curve(ax, prev_c, curr_c, hilb_c, row, decision: str) -> None:
    """先行音リリース（紫）+ 後続音アタック（緑）+ Hilbert（橙）を1軸に描く。"""
    t_ms = TIME_GRID * 1000.0
    dimmed = decision == "reject"
    alpha = 0.35 if dimmed else 1.0
    ax.plot(t_ms, prev_c, color="tab:purple", lw=1.4, alpha=alpha, label="prev (release)")
    ax.plot(t_ms, curr_c, color="tab:green", lw=1.4, alpha=alpha, label="curr (attack)")
    ax.plot(t_ms, hilb_c, color="tab:orange", lw=0.8, alpha=0.6 * alpha, label="hilbert")
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    ax.set_xlim(t_ms[0], t_ms[-1])
    color = {"adopt": "tab:green", "reject": "tab:red", "unrated": "0.5"}[decision]
    bc = "bow+" if row.bow_change else "bow-"
    pc = "pitch+" if row.pitch_change else "pitch-"
    ax.set_title(f"{row.source.split('/')[-1]}|{row.pair_index}  [{decision}] {bc} {pc}",
                 fontsize=8, color=color)
    ax.grid(True, alpha=0.25)
