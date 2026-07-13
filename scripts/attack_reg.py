"""
Attack 回帰パイプライン: 弓速物理指標からの自動ラベル + プレフィックス特徴による連続 i 推論。

オフライン（学習）:
  1. ノート先頭 annotation_window_ms 内の最大弓速加速度（または立ち上がり角度）を算出
  2. 全ノートの分布をパーセンタイル化し [-1, 1] へ写像 → 正解ターゲット i
  3. リアルタイムで取れるプレフィックス Δt 特徴 → Ridge 回帰（接頭辞 k ごと）

推論:
  prefix_scores_reg(bundle, obs) で各 m_event に連続 attack i を返す。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pipeline import pad_hold_last, raw_delta_to_obs_matrix

# ---------------------------------------------------------------------------
# パス・デフォルト
# ---------------------------------------------------------------------------

ATTACK_REG_MODEL_PATH = Path("data/models/a_noS_reg_01.joblib")
REG_TEST_MODEL_PATH = Path("data/models/attack_sharpness_krr.joblib")

_NOTES_CANDIDATES = [
    Path("data/notes_40m/notes_extracted_est.json"),
    Path("data/notes_extracted_est.json"),
    Path("../datasetBuilder/csv/notes_40m/notes_extracted_est.json"),
]

DEFAULT_CONFIG: dict[str, Any] = dict(
    window_ms=1000,
    max_prefix_steps=120,
    annotation_window_ms=100.0,
    metric_name="max_bow_accel",  # or "rise_angle"
    feature_mode="delta",
    use_log1p=False,
    ridge_alpha=1.0,
    random_state=0,
    edge_frac=0.10,
    min_m_events=4,
    holdout_frac=0.15,
)

_attack_reg_cache: Any = None


# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------

@dataclass
class AttackRegBundle:
    """ロード済み回帰モデル + 設定。"""

    reg_models: list
    T_cap: int
    W_ms: int
    feature_mode: str
    use_log1p: bool
    annotation_window_ms: float
    metric_name: str
    edge_frac: float
    ridge_alpha: float
    clip_output: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AttackRegBundle:
        return cls(
            reg_models=list(d["reg_models"]),
            T_cap=int(d["T_cap"]),
            W_ms=int(d["window_ms"]),
            feature_mode=str(d["feature_mode"]),
            use_log1p=bool(d["use_log1p"]),
            annotation_window_ms=float(d["annotation_window_ms"]),
            metric_name=str(d["metric_name"]),
            edge_frac=float(d.get("edge_frac", 0.10)),
            ridge_alpha=float(d.get("ridge_alpha", 1.0)),
            clip_output=bool(d.get("clip_output", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return dict(
            reg_models=self.reg_models,
            T_cap=self.T_cap,
            window_ms=self.W_ms,
            feature_mode=self.feature_mode,
            use_log1p=self.use_log1p,
            annotation_window_ms=self.annotation_window_ms,
            metric_name=self.metric_name,
            edge_frac=self.edge_frac,
            ridge_alpha=self.ridge_alpha,
            clip_output=self.clip_output,
            model_kind="attack_regression",
        )


# ---------------------------------------------------------------------------
# ノート読み込み
# ---------------------------------------------------------------------------

def resolve_notes_json(path: Path | str | None = None) -> Path:
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    for c in _NOTES_CANDIDATES:
        if c.exists():
            return c
    raise FileNotFoundError("notes_extracted_est.json が見つからない")


def load_notes(path: Path | str | None = None) -> list[dict]:
    p = resolve_notes_json(path)
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 物理指標（オフライン正解ラベル用）
# ---------------------------------------------------------------------------

def _note_offs_in_window(note: dict, window_ms: float) -> np.ndarray:
    """ノート相対 [0, min(window_ms, 実長)] のユニーク offset_ms。"""
    start = int(note.get("start_ms", 0))
    end = int(note.get("end_ms", start))
    dur = max(0, end - start)
    w = min(float(window_ms), float(dur))
    evs = [e for e in (note.get("m_events") or []) if int(e.get("note_num", 0)) != 0]
    offs = sorted({int(e["offset_ms"]) for e in evs if 0 <= int(e["offset_ms"]) <= w})
    return np.asarray(offs, dtype=float)


def compute_physical_metric(
    note: dict,
    *,
    window_ms: float = 100.0,
    metric_name: str = "max_bow_accel",
) -> float:
    """
    ノート先頭 window_ms 内の物理指標を返す。計算不能なら NaN。

    max_bow_accel: 弓速 v=1000/Δt [pulse/s] の最大正加速度 [pulse/s per ms]
    rise_angle   : v と t の一次近似傾き [pulse/s per ms]
    """
    offs = _note_offs_in_window(note, window_ms)
    if offs.size < 2:
        return float("nan")

    dts = np.diff(offs)
    dts = np.maximum(dts, 1e-3)
    speeds = 1000.0 / dts

    if metric_name == "rise_angle":
        t_mid = (offs[:-1] + offs[1:]) / 2.0
        if t_mid.size < 2:
            span = max(float(offs[-1] - offs[0]), 1.0)
            return float((speeds[-1] - speeds[0]) / span)
        slope = float(np.polyfit(t_mid, speeds, 1)[0])
        return slope

    if metric_name == "max_bow_accel":
        if speeds.size < 2:
            span = max(float(offs[-1] - offs[0]), 1.0)
            return float((speeds[-1] - speeds[0]) / span)
        d_speed = np.diff(speeds)
        dt_ms = np.maximum(dts[1:], 1.0)
        accel = d_speed / dt_ms
        return float(np.max(accel))

    raise ValueError(f"unknown metric_name: {metric_name!r}")


def percentile_to_i(p: float, *, edge_frac: float = 0.10) -> float:
    """
    パーセンタイル p ∈ [0,1] を i ∈ [-1,1] へ写像。

    下位 edge_frac → [-1, -0.8]、上位 edge_frac → [0.8, 1.0]、中央は線形。
    """
    p = float(np.clip(p, 0.0, 1.0))
    ef = float(edge_frac)
    if p >= 1.0 - ef:
        t = (p - (1.0 - ef)) / ef
        return 0.8 + 0.2 * t
    if p <= ef:
        t = p / ef
        return -1.0 + 0.2 * t
    mid = (p - ef) / (1.0 - 2.0 * ef)
    return -0.8 + 1.6 * mid


def annotate_notes_i(
    notes: list[dict],
    *,
    annotation_window_ms: float = 100.0,
    metric_name: str = "max_bow_accel",
    edge_frac: float = 0.10,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """
    全ノートに i_target を付与したコピーを返す。

    Returns
    -------
    annotated : list[dict]  各 note に i_target, raw_metric を追加
    metrics   : np.ndarray  生指標（NaN 除く順）
    i_targets : np.ndarray  対応する i 値
    """
    raw_metrics = np.array(
        [
            compute_physical_metric(
                n,
                window_ms=annotation_window_ms,
                metric_name=metric_name,
            )
            for n in notes
        ],
        dtype=float,
    )
    valid = np.isfinite(raw_metrics)
    if valid.sum() < 2:
        raise ValueError("有効な物理指標が2本未満")

    vals = raw_metrics[valid]
    order = np.argsort(vals)
    ranks = np.empty_like(vals, dtype=float)
    ranks[order] = np.arange(len(vals), dtype=float)
    percentiles = ranks / max(len(vals) - 1, 1)

    i_all = np.full(len(notes), np.nan, dtype=float)
    i_valid = np.array([percentile_to_i(p, edge_frac=edge_frac) for p in percentiles])
    i_all[valid] = i_valid

    annotated: list[dict] = []
    for n, m, i in zip(notes, raw_metrics, i_all):
        nc = dict(n)
        nc["raw_metric"] = float(m) if np.isfinite(m) else None
        nc["i_target"] = float(i) if np.isfinite(i) else None
        annotated.append(nc)

    return annotated, vals, i_valid


# ---------------------------------------------------------------------------
# 特徴量（推論用プレフィックス）
# ---------------------------------------------------------------------------

def get_delta_until_window_ms(note: dict, window_ms: int) -> np.ndarray:
    """ノート相対 [0, min(window_ms, 実長)] の隣接 Δt [ms]。"""
    offs = _note_offs_in_window(note, float(window_ms))
    if offs.size < 2:
        return np.array([], dtype=float)
    return np.diff(offs)


def note_to_obs(note: dict, bundle: AttackRegBundle) -> tuple[np.ndarray, list[int]]:
    """ノート → (obs_padded, offs_win)。offs_win < 2 なら空。"""
    start = int(note.get("start_ms", 0))
    end = int(note.get("end_ms", start))
    W = min(float(bundle.W_ms), float(max(0, end - start)))
    offs_win = _note_offs_in_window(note, W).astype(int).tolist()
    if len(offs_win) < 2:
        return np.array([]), []
    d_use = np.diff(np.asarray(offs_win, dtype=float))
    d_pad = pad_hold_last(d_use, bundle.T_cap)
    obs = raw_delta_to_obs_matrix(d_pad, bundle.feature_mode, bundle.use_log1p)
    return obs, offs_win


def _prefix_vector(obs: np.ndarray, k: int) -> np.ndarray:
    return obs[: k + 1].ravel()


def _score_at_k_reg(bundle: AttackRegBundle, obs: np.ndarray, k: int) -> float:
    x = _prefix_vector(obs, k).reshape(1, -1)
    pipe = bundle.reg_models[k]
    pred = float(pipe.predict(x)[0])
    if bundle.clip_output:
        pred = float(np.clip(pred, -1.0, 1.0))
    return pred


def prefix_scores_reg(bundle: AttackRegBundle, obs: np.ndarray) -> np.ndarray:
    T = obs.shape[0]
    return np.array([_score_at_k_reg(bundle, obs, k) for k in range(T)])


def compute_attack_for_note(note: dict, bundle: AttackRegBundle) -> list[float]:
    """
    1 ノートの各 m_event に attack 回帰スコアを割り当てる。

    offs_win[k] → reg_sk[k-1]（k >= 1）、k==0 は 0.0。
    """
    evs = sorted(
        [e for e in (note.get("m_events") or []) if int(e.get("note_num", 0)) != 0],
        key=lambda e: int(e["offset_ms"]),
    )
    n_ev = len(evs)
    obs, offs_win = note_to_obs(note, bundle)
    if len(offs_win) < 2:
        return [0.0] * n_ev

    reg_sk = prefix_scores_reg(bundle, obs)
    offs_to_score: dict[int, float] = {}
    for k, t in enumerate(offs_win):
        offs_to_score[int(t)] = float(reg_sk[k - 1]) if k > 0 else 0.0

    return [offs_to_score.get(int(e["offset_ms"]), 0.0) for e in evs]


# ---------------------------------------------------------------------------
# 学習
# ---------------------------------------------------------------------------

def _make_ridge(alpha: float) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=float(alpha))),
    ])


def _compute_t_cap(notes: list[dict], window_ms: int, max_prefix_steps: int) -> int:
    lens = []
    for n in notes:
        d = get_delta_until_window_ms(n, window_ms)
        if d.size > 0:
            lens.append(d.size)
    if not lens:
        return 1
    return min(max_prefix_steps, max(lens))


def build_training_pairs(
    notes: list[dict],
    *,
    T_cap: int,
    window_ms: int,
    feature_mode: str,
    use_log1p: bool,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """接頭辞 k ごとに (X_k, y_k) を返す。y はノート単位の i_target。"""
    seqs: list[tuple[np.ndarray, float]] = []
    for n in notes:
        i_tgt = n.get("i_target")
        if i_tgt is None or not np.isfinite(i_tgt):
            continue
        d = get_delta_until_window_ms(n, window_ms)
        if d.size == 0:
            continue
        obs = raw_delta_to_obs_matrix(pad_hold_last(d, T_cap), feature_mode, use_log1p)
        seqs.append((obs, float(i_tgt)))

    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(T_cap):
        rows: list[np.ndarray] = []
        ys: list[float] = []
        for obs, y in seqs:
            if obs.shape[0] > k:
                rows.append(_prefix_vector(obs, k))
                ys.append(y)
        if rows:
            pairs.append((np.vstack(rows), np.asarray(ys, dtype=float)))
        else:
            pairs.append((np.empty((0, (k + 1) * (2 if feature_mode == "delta_plus_diff" else 1))), np.array([])))
    return pairs


def load_labeled_notes_from_csvs(
    labeled_csvs: list[tuple[Path | str, float]],
    *,
    min_m_events: int | None = None,
) -> list[dict]:
    """CSV ごとに手動 i_target を付けたノート一覧を返す。"""
    import pipeline as pl

    seg_params = pl.load_seg_params()
    min_ev = int(min_m_events if min_m_events is not None else seg_params["min_m_events_per_note"])
    out: list[dict] = []
    for csv_path, i_target in labeled_csvs:
        p = Path(csv_path)
        vec_df = pl.preprocess_csv_to_m_event_vectors_df(p)
        labels = pl.detect_start_labels(vec_df, seg_params)
        notes, _ = pl.segment_notes_from_labels(vec_df, labels, p.name, min_m_events=min_ev)
        for n in notes:
            nc = dict(n)
            nc["i_target"] = float(i_target)
            nc["label_source"] = p.name
            out.append(nc)
    return out


def _fit_attack_regressor_from_annotated(
    annotated: list[dict],
    cfg: dict[str, Any],
) -> AttackRegBundle:
    W = int(cfg["window_ms"])
    T_cap = _compute_t_cap(annotated, W, int(cfg["max_prefix_steps"]))
    fm = str(cfg["feature_mode"])
    ulp = bool(cfg["use_log1p"])
    alpha = float(cfg["ridge_alpha"])

    pairs = build_training_pairs(
        annotated,
        T_cap=T_cap,
        window_ms=W,
        feature_mode=fm,
        use_log1p=ulp,
    )

    reg_models: list[Pipeline] = []
    for k, (X, y) in enumerate(pairs):
        pipe = _make_ridge(alpha)
        if len(y) < 2:
            pipe.fit(np.zeros((1, max(X.shape[1], 1))), np.array([0.0]))
        else:
            pipe.fit(X, y)
        reg_models.append(pipe)

    return AttackRegBundle(
        reg_models=reg_models,
        T_cap=T_cap,
        W_ms=W,
        feature_mode=fm,
        use_log1p=ulp,
        annotation_window_ms=float(cfg["annotation_window_ms"]),
        metric_name=str(cfg["metric_name"]),
        edge_frac=float(cfg["edge_frac"]),
        ridge_alpha=alpha,
    )


def train_attack_regressor(
    notes: list[dict],
    config: dict[str, Any] | None = None,
) -> AttackRegBundle:
    """全ノートの物理指標から自動 i_target を付けて AttackRegBundle を学習する。"""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    annotated, _, _ = annotate_notes_i(
        notes,
        annotation_window_ms=float(cfg["annotation_window_ms"]),
        metric_name=str(cfg["metric_name"]),
        edge_frac=float(cfg["edge_frac"]),
    )
    return _fit_attack_regressor_from_annotated(annotated, cfg)


def train_attack_regressor_from_labeled(
    notes: list[dict],
    config: dict[str, Any] | None = None,
) -> AttackRegBundle:
    """i_target 付き notes から AttackRegBundle を学習する（手動ラベル用）。"""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    annotated = [
        n for n in notes
        if n.get("i_target") is not None and np.isfinite(n["i_target"])
    ]
    if not annotated:
        raise ValueError("i_target 付きノートがない")
    return _fit_attack_regressor_from_annotated(annotated, cfg)


def save_attack_reg(bundle: AttackRegBundle, path: Path | str) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle.to_dict(), p)
    return p


def load_attack_reg(
    path: Path | str | None = None,
    *,
    force_reload: bool = False,
) -> AttackRegBundle:
    global _attack_reg_cache
    p = Path(path) if path is not None else ATTACK_REG_MODEL_PATH
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p

    cacheable = path is None
    if not force_reload and cacheable and _attack_reg_cache is not None:
        return _attack_reg_cache

    d = joblib.load(p)
    bundle = AttackRegBundle.from_dict(d)
    if cacheable:
        _attack_reg_cache = bundle
    return bundle


def evaluate_holdout(
    notes: list[dict],
    bundle: AttackRegBundle,
    *,
    holdout_frac: float = 0.15,
    random_state: int = 0,
) -> dict[str, float]:
    """各ノートの最終 prefix 予測と i_target の相関・MAE。"""
    rng = np.random.default_rng(random_state)
    valid = [n for n in notes if n.get("i_target") is not None and np.isfinite(n["i_target"])]
    if len(valid) < 5:
        return {"n": float(len(valid)), "mae": float("nan"), "corr": float("nan")}

    idx = np.arange(len(valid))
    rng.shuffle(idx)
    n_hold = max(1, int(len(valid) * holdout_frac))
    hold = [valid[i] for i in idx[:n_hold]]

    preds: list[float] = []
    tgts: list[float] = []
    for n in hold:
        obs, offs = note_to_obs(n, bundle)
        if len(offs) < 2:
            continue
        k_last = min(obs.shape[0] - 1, len(offs) - 2)
        preds.append(_score_at_k_reg(bundle, obs, k_last))
        tgts.append(float(n["i_target"]))

    if len(preds) < 2:
        return {"n": float(len(preds)), "mae": float("nan"), "corr": float("nan")}

    p_arr = np.asarray(preds)
    t_arr = np.asarray(tgts)
    mae = float(np.mean(np.abs(p_arr - t_arr)))
    corr = float(np.corrcoef(p_arr, t_arr)[0, 1]) if np.std(p_arr) > 0 and np.std(t_arr) > 0 else float("nan")
    return {"n": float(len(preds)), "mae": mae, "corr": corr}


# ---------------------------------------------------------------------------
# 思念ベクトル統合（43B 用）
# ---------------------------------------------------------------------------

def make_intent_vec_df_reg(
    notes: list[dict],
    bundle: AttackRegBundle | None = None,
    *,
    lp_window_ms: float = 200.0,
    model_path: Path | str | None = None,
) -> "pd.DataFrame":
    """回帰 attack を使った思念ベクトル DataFrame。"""
    import pandas as pd
    from intVec import INTENT_VEC_COLS, INTENT_VEC_DTYPES, _assign_volume_per_note

    if not notes:
        from intVec import empty_intent_vec_df
        return empty_intent_vec_df()

    if bundle is None:
        bundle = load_attack_reg(model_path)

    rows: list[dict[str, Any]] = []
    for ni, note in enumerate(notes):
        start_ms = int(note.get("start_ms", 0))
        atk_scores = compute_attack_for_note(note, bundle)
        evs = sorted(
            [e for e in (note.get("m_events") or []) if int(e.get("note_num", 0)) != 0],
            key=lambda e: int(e["offset_ms"]),
        )
        for j, (ev, atk) in enumerate(zip(evs, atk_scores)):
            rows.append({
                "device_ms": start_ms + int(ev["offset_ms"]),
                "note_num": int(ev.get("note_num", note.get("note_num", 0))),
                "m": int(ev.get("m", 0)),
                "note_idx": ni,
                "onset": j == 0,
                "end": j == len(evs) - 1,
                "attack": float(atk),
                "release": 0.0,
                "volume": 0.0,
            })

    df = pd.DataFrame(rows)
    df["volume"] = _assign_volume_per_note(df, lp_window_ms)
    return df.astype({k: INTENT_VEC_DTYPES[k] for k in INTENT_VEC_COLS if k in df.columns})[INTENT_VEC_COLS]
