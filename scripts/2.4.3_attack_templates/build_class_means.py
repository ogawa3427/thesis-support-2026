#!/usr/bin/env python3
"""2.4.3: 5クラス平均 curr カーブの生成（真onset整列・onsetでdB=0）。

実音源キャッシュ(data/real_violin/cache)から、採否 adopt・pitch_change=1 の遷移を
鋭/普/鈍 × avg_pick(curr adopt) で 極鈍/鈍/普/鋭/極鋭 の5クラスに振り分け、
クラスごとの平均音量カーブを output/class_means.json に書き出す。
弓返し(01=なし / 11=あり)は既定で統合して1つのクラスにまとめる
（--split-machines で従来の10クラスに分けることも可能）。
元スクリプト: projects/dataAnalysis/build_52A_class_means.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS_ROOT = HERE.parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from transition_cache_utils import (  # noqa: E402
    SPEED_TO_TEMPO_CLASS,
    assign_speed_classes_manual,
    avg_pick_curr_included,
    filter_transitions_by_speed_classes,
    load_avg_picks_json,
    load_collected_cache,
    load_picks_json,
    load_speed_classes_json,
    machine_label_4,
    transition_pick_key,
    transition_time_grid,
)

CACHE_DIR = SCRIPTS_ROOT.parent / "data" / "real_violin" / "cache"        # 再生成可能な抽出結果(collected.npz)
ANNO_DIR = SCRIPTS_ROOT.parent / "data" / "real_violin" / "annotations"   # 人手アノテーション(採否・真onset等)

# 左(鈍)→右(鋭)の正典順。極鈍=最も鈍い(i=-1.0) ... 極鋭=最も鋭い(i=+1.0)。
SHARPNESS_LABELS = ["極鈍", "鈍", "普", "鋭", "極鋭"]
TARGET_MACHINES = ("01", "11")


def default_out_dir() -> Path:
    return HERE / "output"


def _interp_at(t_src: np.ndarray, y_src: np.ndarray, t_query: float) -> float:
    valid = np.isfinite(y_src)
    if valid.sum() < 2:
        return float("nan")
    t_v = t_src[valid].astype(float)
    y_v = y_src[valid].astype(float)
    order = np.argsort(t_v)
    t_v, y_v = t_v[order], y_v[order]
    if t_query <= t_v[0]:
        return float(y_v[0])
    if t_query >= t_v[-1]:
        return float(y_v[-1])
    return float(np.interp(t_query, t_v, y_v))


def assign_five_class_label(tempo_class: int, picked_curr: bool) -> str:
    """極鋭/鋭/極鈍/鈍 振り分け（curr 側 avg_pick adopt で picked）。"""
    if tempo_class == 0:
        return "極鋭" if picked_curr else "鋭"
    if tempo_class == 1:
        return "普"
    return "極鈍" if picked_curr else "鈍"


def collect_class_curves(
    *,
    merge_machines: bool = True,
) -> tuple[dict[str, list[np.ndarray]], np.ndarray, dict[str, int], dict[str, int]]:
    """クラスごとに、真onset整列・onsetでdB=0 正規化した curr カーブを収集する。

    平均を取る前の個々のメンバー曲線を返すので、平均計算（build_class_means）と
    メンバー重ね描き（plot_class_comb_overlay）の両方から共通利用できる。

    Returns: (buckets, t_common, member_counts, skipped)
      buckets[class_key] = 各メンバーの音量カーブ(長さ len(t_common))のリスト
    """
    true_onsets_path = ANNO_DIR / "true_onsets.json"
    if not true_onsets_path.is_file():
        raise FileNotFoundError(f"No {true_onsets_path}")
    true_onsets = json.loads(true_onsets_path.read_text(encoding="utf-8"))

    loaded = load_collected_cache(CACHE_DIR / "collected.npz")
    if loaded is None:
        raise FileNotFoundError(f"No collect cache at {CACHE_DIR / 'collected.npz'}")
    curves_prev, curves_curr, curves_hilbert, meta_rows, valley_widths = loaded

    picks = load_picks_json(ANNO_DIR / "picks.json")
    avg_picks = load_avg_picks_json(ANNO_DIR / "avg_picks.json")
    speed_classes = load_speed_classes_json(ANNO_DIR / "speed_classes.json")

    curves_prev, curves_curr, curves_hilbert, meta_rows, valley_widths = (
        filter_transitions_by_speed_classes(
            curves_prev,
            curves_curr,
            curves_hilbert,
            meta_rows,
            valley_widths,
            speed_classes,
            picks=picks,
            pick_decision="adopt",
        )
    )
    assign_speed_classes_manual(meta_rows, speed_classes)

    time_grid = transition_time_grid()
    t_ms_base = time_grid * 1000.0
    t_common = t_ms_base.copy()

    if merge_machines:
        class_keys = SHARPNESS_LABELS
    else:
        class_keys = [f"{m}/{a}" for m in TARGET_MACHINES for a in SHARPNESS_LABELS]
    buckets: dict[str, list[np.ndarray]] = {k: [] for k in class_keys}
    member_counts: dict[str, int] = {k: 0 for k in buckets}
    skipped: dict[str, int] = {
        "no_true_onset": 0,
        "skip_decision": 0,
        "not_pitch_change": 0,
        "no_speed": 0,
    }

    for gid, row in enumerate(meta_rows):
        pk = transition_pick_key(row.source, row.pair_index)
        on = true_onsets.get(pk)
        if not on or on.get("decision") != "use" or not on.get("reviewed"):
            if on and on.get("decision") == "skip":
                skipped["skip_decision"] += 1
            else:
                skipped["no_true_onset"] += 1
            continue

        if row.pitch_change != 1:
            skipped["not_pitch_change"] += 1
            continue

        sc = speed_classes.get(pk)
        if not sc or sc.get("speed") not in SPEED_TO_TEMPO_CLASS:
            skipped["no_speed"] += 1
            continue

        machine = machine_label_4(row.bow_change, row.pitch_change)
        if machine not in TARGET_MACHINES:
            skipped["not_pitch_change"] += 1
            continue

        true_ms = float(on["true_onset_ms"])
        y_raw = curves_curr[gid].astype(float)
        t_aligned = t_ms_base - true_ms
        y0 = _interp_at(t_aligned, y_raw, 0.0)
        if not np.isfinite(y0):
            continue
        y_norm = y_raw - y0

        picked_curr = avg_pick_curr_included(avg_picks, pk, pitch_change=1)
        asd = assign_five_class_label(row.tempo_class, picked_curr)
        class_key = asd if merge_machines else f"{machine}/{asd}"

        y_on_grid = np.array(
            [_interp_at(t_aligned, y_norm, float(t)) for t in t_common],
            dtype=float,
        )
        if np.isfinite(y_on_grid).sum() < 8:
            continue
        buckets[class_key].append(y_on_grid)
        member_counts[class_key] += 1

    return buckets, t_common, member_counts, skipped


def build_class_means(
    *,
    out_dir: Path | None = None,
    merge_machines: bool = True,
) -> Path:
    out_dir = (out_dir or default_out_dir()).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    buckets, t_common, member_counts, skipped = collect_class_curves(
        merge_machines=merge_machines
    )

    classes: dict[str, dict] = {}
    all_y: list[float] = []
    for class_key in sorted(buckets.keys()):
        arrs = buckets[class_key]
        if not arrs:
            classes[class_key] = {
                "count": 0,
                "time_ms": [round(float(t), 3) for t in t_common],
                "curr": [None] * len(t_common),
            }
            continue
        stack = np.stack(arrs, axis=0)
        mean_y = np.nanmean(stack, axis=0)
        finite = np.isfinite(mean_y)
        all_y.extend(mean_y[finite].astype(float).tolist())
        classes[class_key] = {
            "count": len(arrs),
            "time_ms": [round(float(t), 3) for t in t_common],
            "curr": [
                round(float(v), 3) if np.isfinite(v) else None
                for v in mean_y
            ],
        }

    if all_y:
        y_min, y_max = min(all_y), max(all_y)
        pad = max(3.0, 0.08 * (y_max - y_min))
        y_lo, y_hi = y_min - pad, y_max + pad
    else:
        y_lo, y_hi = -40.0, 8.0

    payload = {
        "classes": classes,
        "class_names": SHARPNESS_LABELS if merge_machines else [f"{m}/{a}" for m in TARGET_MACHINES for a in SHARPNESS_LABELS],
        "member_counts": member_counts,
        "skipped": skipped,
        "y_lo": round(y_lo, 3),
        "y_hi": round(y_hi, 3),
        "x_lo_ms": round(float(t_common[0]), 3),
        "x_hi_ms": round(float(t_common[-1]), 3),
        "filters": {
            "true_onsets": "decision=use, reviewed",
            "picks": "adopt",
            "speed": "鋭/普/鈍",
            "machines": list(TARGET_MACHINES),
            "sharpness_split": "極鋭/極鈍=avg_pick curr adopt; 鋭/鈍=otherwise",
        },
    }

    out_path = out_dir / "class_means.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("class means")
    for ck in sorted(member_counts.keys()):
        print(f"  {ck}: n={member_counts[ck]}")
    print(f"skipped: {skipped}")
    print(f"Wrote {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--split-machines",
        action="store_true",
        help="弓返し(01/11)を分けた10クラスで出力する（既定は01+11統合の5クラス）",
    )
    args = parser.parse_args()
    build_class_means(out_dir=args.out_dir, merge_machines=not args.split_machines)


if __name__ == "__main__":
    main()
