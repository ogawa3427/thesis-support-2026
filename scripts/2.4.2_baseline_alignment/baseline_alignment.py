#!/usr/bin/env python3
"""2.4.2: 基準値の設定（真onset整列・onsetでdB=0への再正規化）。

2.4.1 の同梱 collected.npz は、先行音・後続音のSTFTコーム交点 t=0 を基準に
（交点での max(prev,curr) を 0dB として）切り出されている。しかしこの交点は
波形の実際の立ち上がり（真onset）とは一致しないことが多い。

そこで全遷移について音量包絡を目視し、立ち上がりが始まる点を真onsetとして
手動でアノテーションした（`data/real_violin/annotations/true_onsets.json`、
対話UIでの点選定工程そのものは非同梱）。本スクリプトは、その真onsetを
新たな t=0 に置き直し、その時点の音量を 0dB として再正規化する処理を再現する
（この再正規化済みカーブが 2.4.3 のクラス平均の入力になる）。

元スクリプト: projects/dataAnalysis/generate_52A_true_onset_gallery.py
             （対話UI本体、非同梱）+ build_52A_class_means.py（正規化ロジック）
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
    load_collected_cache,
    transition_pick_key,
    transition_time_grid,
)

CACHE_DIR = SCRIPTS_ROOT.parent / "data" / "real_violin" / "cache"
ANNO_DIR = SCRIPTS_ROOT.parent / "data" / "real_violin" / "annotations"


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


def default_out_dir() -> Path:
    return HERE / "output"


def collect_baseline_aligned(
    *,
    cache_path: Path | None = None,
    true_onsets_path: Path | None = None,
) -> tuple[list[dict], np.ndarray, dict[str, int]]:
    """真onset整列・onsetでdB=0 の再正規化を全遷移に適用する。

    Returns: (entries, t_common, stats)
      entries[i] = {"pick_key", "t_raw"(comb基準), "y_raw"(comb基準0dB),
                    "true_onset_ms", "t_aligned", "y_aligned"(真onset基準0dB)}
    """
    cache_path = cache_path or (CACHE_DIR / "collected.npz")
    true_onsets_path = true_onsets_path or (ANNO_DIR / "true_onsets.json")

    loaded = load_collected_cache(cache_path)
    if loaded is None:
        raise FileNotFoundError(f"No collect cache at {cache_path}")
    _curves_prev, curves_curr, _hilbert, meta_rows, _vw = loaded

    if not true_onsets_path.is_file():
        raise FileNotFoundError(f"No {true_onsets_path}")
    true_onsets = json.loads(true_onsets_path.read_text(encoding="utf-8"))

    time_grid = transition_time_grid()
    t_ms_base = time_grid * 1000.0

    entries: list[dict] = []
    stats = {"total": len(meta_rows), "use": 0, "skip": 0, "no_annotation": 0}

    for gid, row in enumerate(meta_rows):
        pk = transition_pick_key(row.source, row.pair_index)
        on = true_onsets.get(pk)
        if not on or not on.get("reviewed"):
            stats["no_annotation"] += 1
            continue
        if on.get("decision") == "skip":
            stats["skip"] += 1
            continue
        if on.get("decision") != "use":
            stats["no_annotation"] += 1
            continue

        true_ms = float(on["true_onset_ms"])
        y_raw = curves_curr[gid].astype(float)
        t_aligned = t_ms_base - true_ms
        y0 = _interp_at(t_aligned, y_raw, 0.0)
        if not np.isfinite(y0):
            continue
        y_aligned = y_raw - y0

        stats["use"] += 1
        entries.append(
            {
                "pick_key": pk,
                "t_raw": t_ms_base,
                "y_raw": y_raw,
                "true_onset_ms": true_ms,
                "t_aligned": t_aligned,
                "y_aligned": y_aligned,
            }
        )

    return entries, t_ms_base, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    args, _ = parser.parse_known_args()

    out_dir = (args.out_dir or default_out_dir()).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    entries, _t_common, stats = collect_baseline_aligned()

    true_onset_ms = np.array([e["true_onset_ms"] for e in entries], dtype=float)
    summary = {
        "stats": stats,
        "true_onset_ms": {
            "mean": round(float(np.mean(true_onset_ms)), 3) if len(true_onset_ms) else None,
            "std": round(float(np.std(true_onset_ms)), 3) if len(true_onset_ms) else None,
            "min": round(float(np.min(true_onset_ms)), 3) if len(true_onset_ms) else None,
            "max": round(float(np.max(true_onset_ms)), 3) if len(true_onset_ms) else None,
        },
    }
    out_json = out_dir / "baseline_alignment_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
