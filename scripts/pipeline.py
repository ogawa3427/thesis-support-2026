"""パイプライン関数群: CSV → m_events → ノート分割 → HMM/SVM スコアリング → gs7 JSON 出力。

各関数は 20_new_notes_prep.ipynb / 31_create_a_ed_playing.ipynb などから抽出・統合したもの。
ノートブック側では from pipeline import ... してこれらを呼ぶ。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from data_utils import (
    a00_time_stamp_normalize,
    a01_split_by_mk,
    a02_k_RAW_to_notenum,
    a03_m_RAW_to_m,
)

# ---------------------------------------------------------------------------
# デフォルトパラメータ（20_new_notes_prep と同値）
# ---------------------------------------------------------------------------
_DEFAULT_SEG_PARAMS: dict[str, float | int] = dict(
    threshold=100.0,
    w_time=0.03886189819175945,
    w_note=325.61405376362114,
    w_updown=467.9078947813519,
    dt_norm_anchor_ms=150.0,
    dt_time_contrib_at_anchor=130.0,
    anchor_w_time=0.1340157400042114,
    rapid_switch_ms=13.0,
    rapid_switch_discount=0.2,
    gap_boost_after_ms=100.0,
    gap_boost_per_ms=0.75,
    min_m_events_per_note=4,
)

_META_CANDIDATES = [
    Path("data/notes_extracted_est_meta.json"),
    Path("data/notes_40m/notes_extracted_est_meta.json"),
    Path("../datasetBuilder/csv/notes_40m/notes_extracted_est_meta.json"),
]

_MODEL_HMM_PATH = Path("data/models/a_noS_hmm_01.joblib")
_MODEL_SVM_PATH = Path("data/models/a_noS_svm_01.joblib")
_IMP_MODEL_PATH = Path("data/models/a_liner_01.json")
_IMP_SEED_PATH = Path("data/models/a_liner_01_seed.json")  # 設計・再生成用

AUTO_SCHEMA = "gs7"


# ---------------------------------------------------------------------------
# セグメンテーション・パラメータ読み込み
# ---------------------------------------------------------------------------

def load_seg_params() -> dict[str, float | int]:
    """meta JSON からセグメンテーション用パラメータを読み込む。見つからなければデフォルト。"""
    for p in _META_CANDIDATES:
        if p.exists():
            meta = json.loads(p.read_text(encoding="utf-8"))
            return {k: type(_DEFAULT_SEG_PARAMS[k])(meta.get(k, _DEFAULT_SEG_PARAMS[k]))
                    for k in _DEFAULT_SEG_PARAMS}
    return dict(_DEFAULT_SEG_PARAMS)


# ---------------------------------------------------------------------------
# CSV パース
# ---------------------------------------------------------------------------

def load_raw_mk_events(csv_path: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """生 CSV から (m_df, k_events_df) を返す。

    - m_df: device_ms, m（生値 1/2/3）
    - k_events_df: device_ms, note_num（MIDI ノート番号、0=無音）
    """
    raw_df = pd.read_csv(csv_path)
    raw_df = a00_time_stamp_normalize(raw_df)
    m_raw_df, k_raw_df = a01_split_by_mk(raw_df)
    k_df = a02_k_RAW_to_notenum(k_raw_df.copy())
    m_df = a03_m_RAW_to_m(m_raw_df.copy())
    k_events = k_df.rename(columns={"k": "note_num"})[["device_ms", "note_num"]].copy()
    return m_df, k_events


def preprocess_csv_to_m_event_vectors_df(csv_path: Path | str) -> pd.DataFrame:
    """CSV → アクティブ m_events DataFrame（clicks 除去・note_num アサイン済み）。

    columns: device_ms, note_num, m
    """
    raw_df = pd.read_csv(csv_path)
    raw_df = a00_time_stamp_normalize(raw_df)
    m_raw_df, k_raw_df = a01_split_by_mk(raw_df)
    k_df = a02_k_RAW_to_notenum(k_raw_df.copy())
    m_df = a03_m_RAW_to_m(m_raw_df.copy())

    k_state_df = (
        k_df.rename(columns={"k": "note_num"})[["device_ms", "note_num"]]
        .sort_values("device_ms")
        .reset_index(drop=True)
    )
    m_sorted_df = m_df.sort_values("device_ms").reset_index(drop=True)
    m_with_note_df = pd.merge_asof(m_sorted_df, k_state_df, on="device_ms", direction="backward")
    m_active_df = m_with_note_df[
        (m_with_note_df["note_num"].fillna(0).astype(int) != 0)
        & (m_with_note_df["m"].fillna(0).astype(int) != 3)
    ].reset_index(drop=True)
    vec_df = m_active_df[["device_ms", "note_num", "m"]].copy()
    return vec_df.astype({"device_ms": int, "note_num": int, "m": int})


def weighted_transition_distances(
    vec_df: pd.DataFrame,
    *,
    w_time: float,
    w_note: float,
    w_updown: float,
    dt_norm_anchor_ms: float = 150.0,
    dt_time_contrib_at_anchor: float = 130.0,
    anchor_w_time: float = 0.1340157400042114,
    rapid_switch_ms: float = 13.0,
    rapid_switch_discount: float = 0.2,
    gap_boost_after_ms: float = 100.0,
    gap_boost_per_ms: float = 0.75,
) -> np.ndarray:
    n = len(vec_df)
    if n < 2:
        return np.array([], dtype=float)

    coords = vec_df[["device_ms", "note_num", "m"]].to_numpy(dtype=float)
    diff = coords[1:] - coords[:-1]
    dt_ms = diff[:, 0]
    m_changed = coords[1:, 2] != coords[:-1, 2]

    dt_scale = (dt_ms / float(dt_norm_anchor_ms)) ** 3
    time_contrib_scale = float(dt_time_contrib_at_anchor) / float(anchor_w_time)

    delta = np.empty_like(diff)
    delta[:, 0] = float(w_time) * dt_scale * time_contrib_scale
    delta[:, 1] = diff[:, 1] * float(w_note)
    delta[:, 2] = diff[:, 2] * float(w_updown)

    rapid_switch_mask = (dt_ms <= float(rapid_switch_ms)) & m_changed
    if np.any(rapid_switch_mask):
        discount = float(np.clip(rapid_switch_discount, 0.0, 1.0))
        delta[rapid_switch_mask, 2] *= discount

    base = np.linalg.norm(delta, axis=1)
    excess = np.maximum(0.0, dt_ms - float(gap_boost_after_ms))
    return base + excess * float(gap_boost_per_ms)


def detect_start_labels(
    vec_df: pd.DataFrame,
    seg_params: dict[str, float | int],
) -> list[str]:
    """vec_df の各遷移に 'start' / '' を付けたラベルリストを返す（長さ n-1）。"""
    n = len(vec_df)
    if n < 2:
        return []

    distances = weighted_transition_distances(
        vec_df,
        w_time=float(seg_params["w_time"]),
        w_note=float(seg_params["w_note"]),
        w_updown=float(seg_params["w_updown"]),
        dt_norm_anchor_ms=float(seg_params["dt_norm_anchor_ms"]),
        dt_time_contrib_at_anchor=float(seg_params["dt_time_contrib_at_anchor"]),
        anchor_w_time=float(seg_params["anchor_w_time"]),
        rapid_switch_ms=float(seg_params["rapid_switch_ms"]),
        rapid_switch_discount=float(seg_params["rapid_switch_discount"]),
        gap_boost_after_ms=float(seg_params["gap_boost_after_ms"]),
        gap_boost_per_ms=float(seg_params["gap_boost_per_ms"]),
    )

    labels = [""] * (n - 1)
    labels[0] = "start"
    for k in range(1, n - 1):
        if float(distances[k]) > float(seg_params["threshold"]):
            labels[k] = "start"
    return labels


def segment_notes_from_labels(
    vec_df: pd.DataFrame,
    labels: list[str],
    source: str,
    *,
    min_m_events: int = 4,
) -> tuple[list[dict], int]:
    """start ラベルに基づき vec_df をノートに分割する。

    Returns:
        (notes, n_skipped) — notes は note dict のリスト、n_skipped はイベント数不足で除外した件数
    """
    n = len(vec_df)
    if n == 0 or not labels:
        return [], 0

    start_indices = [k for k, lbl in enumerate(labels) if lbl == "start"]
    if not start_indices:
        return [], 0

    notes: list[dict] = []
    skipped = 0
    for i, si in enumerate(start_indices):
        ei = start_indices[i + 1] if i + 1 < len(start_indices) else n
        seg = vec_df.iloc[si + 1 : ei + 1]
        if seg.empty:
            continue

        start_ms = int(seg.iloc[0]["device_ms"])
        note_num = int(seg["note_num"].mode().iloc[0])
        m_events = [
            {"offset_ms": int(row["device_ms"]) - start_ms, "m": int(row["m"]), "note_num": int(row["note_num"])}
            for _, row in seg.iterrows()
        ]
        m_events = [e for e in m_events if int(e["note_num"]) != 0]
        if not m_events:
            continue
        if len(m_events) < int(min_m_events):
            skipped += 1
            continue
        end_ms = start_ms + m_events[-1]["offset_ms"]
        notes.append({"source": source, "note_num": note_num, "start_ms": start_ms, "end_ms": end_ms, "m_events": m_events})

    return notes, skipped


def out_json_basename(source_csv: str) -> str:
    """`20260519182934-rec-41mhh_m1.csv` → `rec-41mhh_m1.json`（rec- より前を除去）。"""
    name = Path(source_csv).name
    lo = name.lower()
    marker = "rec-"
    if marker in lo:
        i = lo.index(marker)
        return str(Path(name[i:]).with_suffix(".json"))
    return str(Path(name).with_suffix(".json"))


# ---------------------------------------------------------------------------
# Imp モデル補助関数（u_global_it）
# ---------------------------------------------------------------------------

def _sort_points(points: list[list[float]]) -> list[list[float]]:
    arr = np.asarray(points, dtype=float)
    return arr[np.argsort(arr[:, 0])].tolist()


def _u_at_t(points: list[list[float]], t: float) -> float:
    pts = np.asarray(_sort_points(points), dtype=float)
    if pts.shape[0] == 1:
        return float(pts[0, 1])
    t = float(t)
    x, y = pts[:, 0], pts[:, 1]
    if t <= x[0]:
        x0, x1, y0, y1 = x[0], x[1], y[0], y[1]
        return float(y0) if x1 == x0 else float(y0 + (y1 - y0) * (t - x0) / (x1 - x0))
    if t >= x[-1]:
        return float(y[-1])
    for k in range(len(x) - 1):
        x0, x1 = x[k], x[k + 1]
        if x0 <= t <= x1:
            y0, y1 = y[k], y[k + 1]
            return float(y0) if x1 == x0 else float(y0 + (y1 - y0) * (t - x0) / (x1 - x0))
    return float(y[-1])


def _aligned_pts_stack(data: dict) -> tuple[np.ndarray, np.ndarray]:
    m: dict[float, list] = {}
    for s in data["samples"]:
        m[float(s["i"])] = s["points"]
    iks = np.asarray(sorted(m.keys()), dtype=float)
    rows: list[np.ndarray] = []
    n_expect: int | None = None
    for ik in iks:
        pts = np.asarray(_sort_points(m[float(ik)]), dtype=float)
        if n_expect is None:
            n_expect = int(pts.shape[0])
        elif int(pts.shape[0]) != n_expect:
            raise ValueError(f"各 i の points 本数が一致しない: i={ik}")
        rows.append(pts)
    return iks, np.stack(rows, axis=0)


def _lerp_1d(x_nodes: np.ndarray, y_nodes: np.ndarray, x: float) -> float:
    x_nodes = np.asarray(x_nodes, dtype=float).ravel()
    y_nodes = np.asarray(y_nodes, dtype=float).ravel()
    order = np.argsort(x_nodes)
    x_nodes, y_nodes = x_nodes[order], y_nodes[order]
    x = float(x)
    n = len(x_nodes)
    if n == 1:
        return float(y_nodes[0])
    if x <= x_nodes[0]:
        x0, x1, y0, y1 = x_nodes[0], x_nodes[1], y_nodes[0], y_nodes[1]
        return float(y0) if x1 == x0 else float(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
    if x >= x_nodes[-1]:
        x0, x1, y0, y1 = x_nodes[-2], x_nodes[-1], y_nodes[-2], y_nodes[-1]
        return float(y1) if x1 == x0 else float(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
    for j in range(n - 1):
        x0, x1 = x_nodes[j], x_nodes[j + 1]
        if x0 <= x <= x1:
            y0, y1 = y_nodes[j], y_nodes[j + 1]
            return float(y0) if x1 == x0 else float(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
    return float(y_nodes[-1])


def _composite_polyline_at_i(data: dict, i_query: float) -> list[list[float]]:
    iks, stack = _aligned_pts_stack(data)
    _, N, _ = stack.shape
    return [
        [_lerp_1d(iks, stack[:, j, 0], i_query), _lerp_1d(iks, stack[:, j, 1], i_query)]
        for j in range(N)
    ]


def _u_global_it_raster(imp_data: dict, i_query: float, t: float) -> float:
    """ラスタ imp モデル (a_liner_XX.json) から u(i,t) を双線形補間で返す。"""
    u = imp_data["_u_arr"]
    i0, i1 = float(imp_data["i0"]), float(imp_data["i1"])
    t0, t1 = float(imp_data["t0"]), float(imp_data["t1"])
    di = float(imp_data["di"])
    dt = float(imp_data["dt"])

    i_q = float(np.clip(float(i_query), i0, i1))
    t_q = float(np.clip(float(t), t0, t1))

    fi = (i_q - i0) / di if di else 0.0
    ft = (t_q - t0) / dt if dt else 0.0

    ni, nt = u.shape
    i0i = min(max(int(np.floor(fi)), 0), ni - 2)
    i1i = i0i + 1
    t0i = min(max(int(np.floor(ft)), 0), nt - 2)
    t1i = t0i + 1

    wi = fi - i0i
    wt = ft - t0i

    return float(
        (1.0 - wi) * (1.0 - wt) * u[i0i, t0i]
        + (1.0 - wi) * wt * u[i0i, t1i]
        + wi * (1.0 - wt) * u[i1i, t0i]
        + wi * wt * u[i1i, t1i]
    )


def _u_global_it_samples(imp_data: dict, i_query: float, t: float) -> float:
    """seed JSON (samples 折れ線) から u(i,t) を返す。"""
    pts = _composite_polyline_at_i(imp_data, float(i_query))
    return _u_at_t(pts, float(t))


def u_global_it(imp_data: dict, i_query: float, t: float) -> float:
    """Imp モデル: i（スコア）と t（ノート内オフセット ms）から volume 値 [U_MIN, U_MAX] を返す。"""
    if imp_data.get("_imp_kind") == "raster" or (
        "u" in imp_data and "samples" not in imp_data
    ):
        return _u_global_it_raster(imp_data, i_query, t)
    return _u_global_it_samples(imp_data, i_query, t)


def load_imp_model(path: Path | str) -> dict:
    """
    imp モデル JSON を読み込む。

    - a_liner_XX.json（ラスタ）: t0/t1/dt/i0/i1/di + u グリッド
    - a_liner_XX_seed.json（設計）: samples 折れ線（編集用）
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "samples" in data:
        data["_imp_kind"] = "samples"
        return data
    if "u" in data and "t0" in data:
        data = dict(data)
        data["_imp_kind"] = "raster"
        data["_u_arr"] = np.asarray(data["u"], dtype=float)
        return data
    raise ValueError(f"{path}: 'samples' またはラスタ 'u'+'t0' が必要")


def load_imp_samples(path: Path | str) -> dict:
    """seed 形式 (samples) のみ読み込む。実モデルは load_imp_model を使う。"""
    data = load_imp_model(path)
    if data.get("_imp_kind") != "samples":
        raise ValueError(
            f"{path}: seed 形式 (samples) が必要。実モデルは load_imp_model を使う"
        )
    return data


# ---------------------------------------------------------------------------
# モデルバンドル
# ---------------------------------------------------------------------------

@dataclass
class ModelBundle:
    """ロード済みモデル＋設定をひとまとめにしたデータクラス。"""
    hmm_h: Any
    hmm_l: Any
    W_ms: int
    feature_mode: str
    use_log1p: bool
    hmm_norm: str
    hmm_scale: float
    svm_models: list
    T_cap: int
    LABEL_H: int
    LABEL_L: int
    svm_prob: bool
    svm_scale: float
    imp_data: dict
    U_MIN: float
    U_MAX: float


def load_models(
    *,
    hmm_path: Path = _MODEL_HMM_PATH,
    svm_path: Path = _MODEL_SVM_PATH,
    imp_path: Path = _IMP_MODEL_PATH,
) -> ModelBundle:
    """joblib / JSON からモデルをロードして ModelBundle を返す。"""
    hmm_b = joblib.load(hmm_path)
    svm_b = joblib.load(svm_path)
    imp_data = load_imp_model(imp_path)
    u_bounds = imp_data.get("u_bounds", [0, 127])
    return ModelBundle(
        hmm_h=hmm_b["hmm_h"],
        hmm_l=hmm_b["hmm_l"],
        W_ms=int(hmm_b["window_ms"]),
        feature_mode=str(hmm_b["feature_mode"]),
        use_log1p=bool(hmm_b["use_log1p"]),
        hmm_norm=str(hmm_b.get("hmm_norm", "tanh")),
        hmm_scale=float(hmm_b.get("hmm_norm_scale", 5.0)),
        svm_models=list(svm_b["svm_models"]),
        T_cap=int(svm_b["T_cap"]),
        LABEL_H=int(svm_b["LABEL_H"]),
        LABEL_L=int(svm_b["LABEL_L"]),
        svm_prob=bool(svm_b.get("svm_probability", True)),
        svm_scale=float(svm_b.get("svm_norm_scale", 2.0)),
        imp_data=imp_data,
        U_MIN=float(u_bounds[0]),
        U_MAX=float(u_bounds[1]),
    )


# ---------------------------------------------------------------------------
# 推論ユーティリティ
# ---------------------------------------------------------------------------

def pad_hold_last(delta: np.ndarray, target_len: int) -> np.ndarray:
    d = delta.astype(float).copy()
    if d.size >= target_len:
        return d[:target_len]
    return np.concatenate([d, np.full(target_len - d.size, d[-1], dtype=float)])


def raw_delta_to_obs_matrix(delta1d: np.ndarray, feature_mode: str, use_log1p: bool) -> np.ndarray:
    d = delta1d.astype(float).copy()
    if use_log1p:
        d = np.log1p(np.maximum(d, 0.0))
    T = d.shape[0]
    if feature_mode == "delta":
        return d.reshape(T, 1)
    if feature_mode == "delta_plus_diff":
        prev = np.r_[d[0], d[:-1]]
        return np.column_stack([d, d - prev])
    raise ValueError(feature_mode)


def prefix_scores_hmm(bundle: ModelBundle, obs: np.ndarray) -> np.ndarray:
    T = obs.shape[0]
    la = np.array([bundle.hmm_h.score(obs[: j + 1]) for j in range(T)])
    lb = np.array([bundle.hmm_l.score(obs[: j + 1]) for j in range(T)])
    diff = la - lb
    if bundle.hmm_norm == "tanh":
        return np.tanh(diff / bundle.hmm_scale)
    return np.clip(diff / bundle.hmm_scale, -1.0, 1.0)


def _prefix_vector(obs: np.ndarray, k: int) -> np.ndarray:
    return obs[: k + 1].ravel()


def _score_at_k_svm(bundle: ModelBundle, obs: np.ndarray, k: int) -> float:
    x = _prefix_vector(obs, k).reshape(1, -1)
    pipe = bundle.svm_models[k]
    if bundle.svm_prob:
        proba = pipe.predict_proba(x)[0]
        idx = list(pipe.named_steps["svc"].classes_).index(bundle.LABEL_H)
        return 2.0 * float(proba[idx]) - 1.0
    return float(np.tanh(float(pipe.decision_function(x)[0]) / bundle.svm_scale))


def prefix_scores_svm(bundle: ModelBundle, obs: np.ndarray) -> np.ndarray:
    T = obs.shape[0]
    return np.array([_score_at_k_svm(bundle, obs, j) for j in range(T)])


def _note_delta_obs(note: dict, bundle: ModelBundle) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """ノート → (obs_hmm, obs_svm_padded, offs_win)。offs_win < 2 なら空。"""
    start = int(note.get("start_ms", 0))
    end = int(note.get("end_ms", start))
    W = min(float(bundle.W_ms), float(max(0, end - start)))
    evs = sorted(
        [e for e in (note.get("m_events") or []) if int(e.get("note_num", 0)) != 0],
        key=lambda e: int(e["offset_ms"]),
    )
    offs_win = sorted({int(e["offset_ms"]) for e in evs if 0 <= int(e["offset_ms"]) <= W})
    if len(offs_win) < 2:
        return np.array([]), np.array([]), []
    d_use = np.diff(np.asarray(offs_win, dtype=float))
    obs_h = raw_delta_to_obs_matrix(d_use, bundle.feature_mode, bundle.use_log1p)
    d_pad = pad_hold_last(d_use, bundle.T_cap)
    obs_s = raw_delta_to_obs_matrix(d_pad, bundle.feature_mode, bundle.use_log1p)
    return obs_h, obs_s, offs_win


def compute_note_scores(bundle: ModelBundle, notes: list[dict]) -> list[dict]:
    """各ノートの HMM / SVM prefix スコア列を返す（可視化用）。

    Returns:
        list of {note_index, hmm_sk, svm_sk, offs_win, note_num, start_ms}
    """
    results = []
    for ni, note in enumerate(notes):
        obs_h, obs_s, offs_win = _note_delta_obs(note, bundle)
        if len(offs_win) < 2:
            results.append({
                "note_index": ni,
                "note_num": note.get("note_num", 0),
                "start_ms": note.get("start_ms", 0),
                "hmm_sk": np.array([]),
                "svm_sk": np.array([]),
                "offs_win": [],
            })
            continue
        hmm_sk = prefix_scores_hmm(bundle, obs_h)
        svm_sk = prefix_scores_svm(bundle, obs_s)
        results.append({
            "note_index": ni,
            "note_num": note.get("note_num", 0),
            "start_ms": note.get("start_ms", 0),
            "hmm_sk": hmm_sk,
            "svm_sk": svm_sk,
            "offs_win": offs_win,
        })
    return results


def volume_rows_for_variant(
    bundle: ModelBundle,
    notes: list[dict],
    variant: str,
) -> list[tuple[int, int, int, int]]:
    """notes → volume 行リスト (ms_abs, value, note_index, k)。variant は 'hmm' or 'svm'。"""
    assert variant in ("hmm", "svm")
    rows: list[tuple[int, int, int, int]] = []
    for ni, note in enumerate(notes):
        obs_h, obs_s, offs_win = _note_delta_obs(note, bundle)
        if len(offs_win) < 2:
            continue
        hmm_sk = prefix_scores_hmm(bundle, obs_h)
        svm_sk = prefix_scores_svm(bundle, obs_s)

        start = int(note.get("start_ms", 0))
        end = int(note.get("end_ms", start))
        W = min(float(bundle.W_ms), float(max(0, end - start)))
        evs = sorted(
            [e for e in (note.get("m_events") or []) if int(e.get("note_num", 0)) != 0],
            key=lambda e: int(e["offset_ms"]),
        )
        pos = {t: m for m, t in enumerate(offs_win)}

        for k, e in enumerate(evs):
            t_k = int(e["offset_ms"])
            if t_k > W or t_k not in pos:
                continue
            m_idx = pos[t_k]
            if m_idx == 0:
                continue
            j = m_idx - 1
            sk = hmm_sk if variant == "hmm" else svm_sk
            if j >= len(sk):
                continue
            i_v = float(sk[j])
            try:
                u_v = float(u_global_it(bundle.imp_data, i_v, float(t_k)))
            except Exception:
                continue
            val = int(np.clip(np.rint(u_v), bundle.U_MIN, bundle.U_MAX))
            rows.append((start + t_k, val, ni, k))

    rows.sort(key=lambda r: (r[0], r[2], r[3]))
    return rows


def build_gs7_payload(rows: list[tuple[int, int, int, int]]) -> dict:
    vol = [{"ms": int(ms), "value": int(v)} for ms, v, _, _ in rows]
    return {"autoSchema": AUTO_SCHEMA, "volume": vol, "attack": [], "release": []}


# ---------------------------------------------------------------------------
# dataset 用 note isolation（a13 ではなく start ラベル分割）
# ---------------------------------------------------------------------------

def isolate_notes_intervals_from_csv(
    csv_path: Path | str,
    *,
    seg_params: dict[str, float | int] | None = None,
) -> list[dict[str, Any]]:
    """`detect_start_labels` + `segment_notes_from_labels` でノート区間を返す。

    dataset/*.json / アノテ UI 向け。`note_num=0` は除外。
    """
    csv_path = Path(csv_path)
    if seg_params is None:
        seg_params = load_seg_params()
    vec_df = preprocess_csv_to_m_event_vectors_df(csv_path)
    if len(vec_df) < 2:
        return []
    labels = detect_start_labels(vec_df, seg_params)
    notes, _ = segment_notes_from_labels(
        vec_df,
        labels,
        csv_path.name,
        min_m_events=int(seg_params["min_m_events_per_note"]),
    )
    return [
        {
            "file": csv_path.name,
            "note_num": int(n["note_num"]),
            "start_ms": float(n["start_ms"]),
            "end_ms": float(n["end_ms"]),
        }
        for n in notes
        if int(n["note_num"]) != 0
    ]


# ---------------------------------------------------------------------------
# メインパイプライン
# ---------------------------------------------------------------------------

def run_csv_pipeline(
    csv_path: Path | str,
    bundle: ModelBundle,
    seg_params: dict | None = None,
    out_dir: Path | str = Path("output/json"),
) -> tuple[list[dict], Path, Path, Path]:
    """CSV 1ファイル → ノート抽出 → HMM/SVM → 3つの JSON 出力。

    Returns:
        (notes, notes_json_path, hmm_json_path, svm_json_path)
    """
    csv_path = Path(csv_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if seg_params is None:
        seg_params = load_seg_params()

    vec_df = preprocess_csv_to_m_event_vectors_df(csv_path)
    if len(vec_df) < 2:
        raise ValueError(f"{csv_path.name}: active m_events < 2")

    labels = detect_start_labels(vec_df, seg_params)
    notes, n_skipped = segment_notes_from_labels(
        vec_df, labels, csv_path.name,
        min_m_events=int(seg_params["min_m_events_per_note"]),
    )

    base = out_json_basename(csv_path.name)
    stem = Path(base).stem
    notes_path = out_dir / f"{stem}.json"
    hmm_path = out_dir / f"{stem}_hmm.json"
    svm_path = out_dir / f"{stem}_svm.json"

    notes_path.write_text(json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8")
    rh = volume_rows_for_variant(bundle, notes, "hmm")
    rs = volume_rows_for_variant(bundle, notes, "svm")
    hmm_path.write_text(json.dumps(build_gs7_payload(rh), indent=2, ensure_ascii=False), encoding="utf-8")
    svm_path.write_text(json.dumps(build_gs7_payload(rs), indent=2, ensure_ascii=False), encoding="utf-8")

    return notes, notes_path, hmm_path, svm_path
