"""transition_cache_utils — 2.5.2節が使うキャッシュ読み込みだけを切り出したモジュール。

`projects/realData/myScripts/extract_transition_templates.py` から、
実音源STFT抽出などの重い依存(soundfile, harmonic_loudness, note_pipeline)を
必要としない部分だけを移植したもの。生成側のロジックは元ファイルを参照。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TRANSITION_PRE_S = 0.20
TRANSITION_POST_ONSET_S = 0.40
TRANSITION_POST_S = TRANSITION_POST_ONSET_S + TRANSITION_PRE_S
CAPTURE_PRE_S = 0.35
CAPTURE_POST_S = TRANSITION_POST_ONSET_S + 0.20
TEMPLATE_LEN = 256
SR = 48_000

COLLECT_CACHE_VERSION = (
    f"pre{TRANSITION_PRE_S}_post{TRANSITION_POST_S}_"
    f"cap{CAPTURE_PRE_S}_{CAPTURE_POST_S}_len{TEMPLATE_LEN}_sr{SR}_nopoly_score_dur"
)

SPEED_TO_TEMPO_CLASS = {"急": 0, "普": 1, "緩": 2}


@dataclass
class TransitionRow:
    source: str
    pair_index: int
    bow_change: int
    pitch_change: int
    tempo_class: int
    class_id: int
    ioi_ms: float
    valley_width_ms: float
    valley_depth_db: float
    gap_s: float
    curr_duration_s: float = 0.0
    prev_duration_s: float = 0.0


def transition_time_grid(n: int = TEMPLATE_LEN) -> np.ndarray:
    return np.linspace(-TRANSITION_PRE_S, TRANSITION_POST_S, n, dtype=np.float64)


def transition_pick_key(source: str, pair_index: int) -> str:
    return f"{source}|{pair_index}"


def machine_label_4(bow_change: int, pitch_change: int) -> str:
    return f"{int(bow_change)}{int(pitch_change)}"


def full_class_id(artic_id: int, tempo_class: int) -> int:
    return artic_id * 3 + tempo_class


def load_picks_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_speed_classes_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_avg_picks_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _avg_pick_entry_decision(entry: dict | None, channel: str, *, pitch_change: int) -> str | None:
    if not isinstance(entry, dict):
        return None
    if pitch_change:
        if channel in entry and entry[channel] in ("adopt", "reject"):
            return str(entry[channel])
        legacy = entry.get("decision")
        if legacy in ("adopt", "reject"):
            return str(legacy)
        return None
    legacy = entry.get("decision")
    if legacy in ("adopt", "reject"):
        return str(legacy)
    return None


def avg_pick_curr_included(avg_picks: dict, pick_key: str, *, pitch_change: int) -> bool:
    dec = _avg_pick_entry_decision(avg_picks.get(pick_key), "curr", pitch_change=pitch_change)
    return dec == "adopt"


def filter_transitions_by_speed_classes(
    curves_prev: list[np.ndarray],
    curves_curr: list[np.ndarray],
    curves_hilbert: list[np.ndarray],
    meta_rows: list[TransitionRow],
    valley_widths: list[float],
    speed_classes: dict,
    *,
    picks: dict | None = None,
    pick_decision: str = "adopt",
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[TransitionRow], list[float]]:
    """急/普/緩 が付与済みの遷移だけを残す。picks を渡すと採否も併せて絞り込む。"""
    out_prev: list[np.ndarray] = []
    out_curr: list[np.ndarray] = []
    out_hilbert: list[np.ndarray] = []
    out_meta: list[TransitionRow] = []
    out_vw: list[float] = []

    for idx, row in enumerate(meta_rows):
        key = transition_pick_key(row.source, row.pair_index)
        if picks is not None:
            entry = picks.get(key)
            if not entry or entry.get("decision") != pick_decision:
                continue
        sc = speed_classes.get(key)
        if not sc or sc.get("speed") not in SPEED_TO_TEMPO_CLASS:
            continue
        out_prev.append(curves_prev[idx])
        out_curr.append(curves_curr[idx])
        out_hilbert.append(curves_hilbert[idx])
        out_meta.append(row)
        out_vw.append(valley_widths[idx])

    return out_prev, out_curr, out_hilbert, out_meta, out_vw


def assign_speed_classes_manual(meta_rows: list[TransitionRow], speed_classes: dict) -> None:
    """speed_classes.json (急/普/緩) から tempo_class / class_id を上書きする。"""
    for row in meta_rows:
        key = transition_pick_key(row.source, row.pair_index)
        sc = speed_classes.get(key)
        if not sc:
            continue
        speed = sc.get("speed")
        if speed not in SPEED_TO_TEMPO_CLASS:
            continue
        tc = SPEED_TO_TEMPO_CLASS[speed]
        row.tempo_class = tc
        row.class_id = full_class_id((row.bow_change << 1) | row.pitch_change, tc)


def _curves_from_stack(stack: np.ndarray) -> list[np.ndarray]:
    return [stack[i] for i in range(stack.shape[0])]


def _meta_rows_from_npz(data) -> list[TransitionRow]:
    n = int(data["pair_index"].shape[0])
    sources = data["source"]
    curr_dur = data["curr_duration_s"] if "curr_duration_s" in data else np.zeros(n)
    prev_dur = data["prev_duration_s"] if "prev_duration_s" in data else np.zeros(n)
    return [
        TransitionRow(
            source=str(sources[i]),
            pair_index=int(data["pair_index"][i]),
            bow_change=int(data["bow_change"][i]),
            pitch_change=int(data["pitch_change"][i]),
            tempo_class=int(data["tempo_class"][i]),
            class_id=int(data["class_id"][i]),
            ioi_ms=float(data["ioi_ms"][i]),
            valley_width_ms=float(data["valley_width_ms"][i]),
            valley_depth_db=float(data["valley_depth_db"][i]),
            gap_s=float(data["gap_s"][i]),
            curr_duration_s=float(curr_dur[i]),
            prev_duration_s=float(prev_dur[i]),
        )
        for i in range(n)
    ]


def load_collected_cache(
    path: Path,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[TransitionRow], list[float]] | None:
    if not path.is_file():
        return None
    data = np.load(path, allow_pickle=True)
    try:
        if str(data["cache_version"][0]) != COLLECT_CACHE_VERSION:
            print(f"  [cache stale] {path} (params changed; re-collect or force=True)")
            return None
    except KeyError:
        print(f"  [cache stale] {path} (no version tag)")
        return None
    curves_prev = _curves_from_stack(data["curves_prev"])
    curves_curr = _curves_from_stack(data["curves_curr"])
    curves_hilbert = _curves_from_stack(data["curves_hilbert"])
    meta_rows = _meta_rows_from_npz(data)
    valley_widths = data["valley_widths"].tolist()
    return curves_prev, curves_curr, curves_hilbert, meta_rows, valley_widths
