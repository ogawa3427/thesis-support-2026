"""Reusable dataframe helpers for this project."""

from __future__ import annotations

import heapq
import math
from pathlib import Path
from enum import IntEnum
from typing import Any, Literal

import pandas as pd
from tone_table import scan_code_to_note


def _time_column(df: pd.DataFrame, preferred: str) -> str:
    if preferred in df.columns:
        return preferred
    for c in ("device_ms", "ms", "devicems"):
        if c in df.columns:
            return c
    raise KeyError(f"No time column in dataframe (tried {preferred}, device_ms, ms, devicems)")


def _normalize_time_col(df: pd.DataFrame, preferred: str = "device_ms") -> pd.DataFrame:
    tcol = _time_column(df, preferred)
    if tcol != preferred:
        return df.rename(columns={tcol: preferred})
    return df


def a00_time_stamp_normalize(df: pd.DataFrame) -> pd.DataFrame:
    #全レコードの最初のタイムスタンプを0にしてそっからあとは引き算でガーーっと
    df["devicems"] = df["devicems"] - df["devicems"].min()
    return df


def a01_split_by_mk(df: pd.DataFrame, mk_col: str = "mk") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataframe into rows where mk is 'm' and 'k'."""
    m_df = df[df[mk_col] == "m"].copy()
    k_df = df[df[mk_col] == "k"].copy()
    return m_df, k_df


def a02_k_RAW_to_notenum(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw k1/k2 to normalized columns: device_ms, k."""
    out_df = df.copy()

    # 列名のゆらぎを吸収
    ms_col = "device_ms" if "device_ms" in out_df.columns else ("ms" if "ms" in out_df.columns else "devicems")
    mk_col = "k" if "k" in out_df.columns else "mk"

    # k1優先。k2が押下中ならk2を採用。両方0なら入力なし
    raw_code = out_df["k1"].where(out_df["k1"] != 0, out_df["k2"])
    out_df["k"] = raw_code.apply(lambda x: scan_code_to_note(int(x)) if x != 0 else 0)

    result_df = out_df[[ms_col, mk_col, "k"]].copy()
    result_df = result_df.rename(columns={ms_col: "device_ms", mk_col: "mk"})
    # 押下イベントのみ扱いたいので mk='k' を残す
    result_df = result_df[result_df["mk"] == "k"][["device_ms", "k"]].reset_index(drop=True)
    return result_df


def a03_m_RAW_to_m(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw m-side data to normalized columns: device_ms, m."""
    out_df = df.copy()

    # 列名のゆらぎを吸収
    ms_col = "device_ms" if "device_ms" in out_df.columns else ("ms" if "ms" in out_df.columns else "devicems")
    mk_col = "k" if "k" in out_df.columns else "mk"

    # m側はk1の値を使う。k1が0ならk2を補助的に使う
    raw_m = out_df["k1"].where(out_df["k1"] != 0, out_df["k2"])
    out_df["m"] = raw_m.where(raw_m != 0, None)

    result_df = out_df[[ms_col, mk_col, "m"]].copy()
    result_df = result_df.rename(columns={ms_col: "device_ms", mk_col: "mk"})
    result_df = result_df[result_df["mk"] == "m"][["device_ms", "m"]].reset_index(drop=True)
    return result_df


def a04_m_to_noted_m(m_df: pd.DataFrame, k_df: pd.DataFrame) -> pd.DataFrame:
    """Replace m values with latest k note number at each m timestamp."""
    if m_df.empty or k_df.empty:
        return pd.DataFrame(columns=["device_ms", "m"])

    m_work = m_df[["device_ms", "m"]].dropna().copy()
    k_work = k_df[["device_ms", "k"]].dropna().copy()

    m_work = m_work.sort_values("device_ms")
    k_work = k_work.sort_values("device_ms")

    aligned = pd.merge_asof(
        m_work,
        k_work,
        on="device_ms",
        direction="backward",
    )
    aligned["m"] = aligned["k"]
    return aligned[["device_ms", "m"]].dropna(subset=["m"]).reset_index(drop=True)


def a05_k_and_m_to_sound_on_off(df: pd.DataFrame) -> pd.DataFrame:
    """Convert k and m data to sound on/off events dataframe."""
        #   devicems mk  k1  k2
    if df.empty:
        return pd.DataFrame(columns=["devicems", "value", "note_num"])

    current_note = 0
    past_note = 0
    scrPulseEvent = False
    isPassed = False
    last_bow_dir: int | None = None
    last_bow_dir: int | None = None
    SUS_BORDER = 70


    # passedイベントを挿入
    m_df, k_df = a01_split_by_mk(df)
    # m_dfのindex振り直して
    m_df = m_df.reset_index(drop=True)
    # m_dfについて前回のmイベントからSUS_BORDERms以上devicemsが経過している行を探し、もしあればその時刻のp行を作成してp_dfの末尾に追加する
    p_df = pd.DataFrame(columns=df.columns)
    for index, row in m_df.iterrows():
        if index == 0:
            pass
        else:
            if row["device_ms"] - m_df.iloc[index-1]["device_ms"] > SUS_BORDER:
                new_row = (
                    pd.DataFrame([{"device_ms": m_df.iloc[index - 1]["device_ms"] + SUS_BORDER, "mk": "p"}])
                    .reindex(columns=df.columns, fill_value=0)
                )
                p_df = pd.concat([p_df, new_row], ignore_index=True)
                # print("added p row at", m_df.iloc[index-1]["device_ms"] + SUS_BORDER)
            else:
                pass
    # print(p_df)
    df = pd.concat([df, p_df], ignore_index=True)
    # devicemsが同じ場合はmk='p'を先に並べる
    df["_mk_prio"] = (df["mk"] != "p").astype(int)
    df = (
        df.sort_values(["device_ms", "_mk_prio"], kind="mergesort")
        .drop(columns="_mk_prio")
        .reset_index(drop=True)
    )

    stateMachine = "OFF"
    eventFlag_c1 = False
    eventFlag_c2 = False
    eventFlag_c_c2 = False

    s_df = pd.DataFrame(columns=["device_ms", "value", "note_num"])

    # 遷移条件のための値を作る


    for index, row in df.iterrows():
        if row["mk"] == "k":
            # print("k", row["devicems"], row["k"])
            current_note = row["k"]
            # print("k", row["device_ms"], row["k"], "current_note", current_note, "past_note", past_note)

        elif row["mk"] == "m":
            scrPulseEvent = True
            # print("m", row["devicems"], row["k"])
        elif row["mk"] == "p":
            # print("p", row["device_ms"])
            isPassed = True;

        # 親遷移
        if stateMachine == "OFF":
            if current_note != 0 and scrPulseEvent == True:
                stateMachine = "ON" #C1
                eventFlag_c1 = True
            else:
                pass #C3
        elif stateMachine == "ON":
            if current_note == 0 or isPassed == True:
                stateMachine = "OFF" #C2
                eventFlag_c2 = True
            else:
                pass #C4

        # 子遷移
        if current_note != past_note and past_note != 0:
            # print("add Change event at", past_note, "to", current_note, "at", row["device_ms"])
            eventFlag_c_c2 = True

        # 出力
        if eventFlag_c1 == True:
            # print("add ON event at", current_note, "at", row["device_ms"])
            s_df = pd.concat([s_df, pd.DataFrame([[row["device_ms"], 1, current_note]], columns=s_df.columns)], ignore_index=True)
        elif eventFlag_c2 == True:
            # if isPassed == True:
                # print("add OFF event at", past_note, "at", row["device_ms"], "current_note", current_note, "isPassed", isPassed)
            s_df = pd.concat([s_df, pd.DataFrame([[row["device_ms"], 0, past_note]], columns=s_df.columns)], ignore_index=True)
        elif eventFlag_c_c2 == True:
            # print("add Change event at", past_note, "to", current_note, "at", row["device_ms"])
            s_df = pd.concat([s_df, pd.DataFrame([[row["device_ms"], 0, past_note]], columns=s_df.columns)], ignore_index=True)
            s_df = pd.concat([s_df, pd.DataFrame([[row["device_ms"], 1, current_note]], columns=s_df.columns)], ignore_index=True)

        # 次へ
        past_note = current_note
        isPassed = False
        eventFlag_c1 = False
        eventFlag_c2 = False
        eventFlag_c_c2 = False          

    return s_df


def a10_m_gaps_to_passed_flags(
    m_df: pd.DataFrame,
    *,
    window: int = 20,
    r_cut: float = 2.0,
    r_cont: float = 1.5,
    confirm_k: int = 2,
) -> pd.DataFrame:
    """
    mイベント間隔Δtをローカル平均で正規化して、通過判定フラグを作る。

    - dt_ms: 連続mイベントの差分
    - mu_ms: dt_msの移動平均（直近window個、ただし「今のdt」は平均に入れない）
    - r: dt_ms / mu_ms
    - is_not_passed: (timeKeep - pastTime < border) 相当のフラグ
      - r > r_cut が confirm_k 回連続 → False（切断）
      - r < r_cont が confirm_k 回連続 → True（継続）
      - それ以外は保持

    返り値は m_df と同じ順序の `device_ms` を持つDataFrame。
    """
    if m_df.empty:
        return pd.DataFrame(columns=["device_ms", "dt_ms", "mu_ms", "r", "is_not_passed", "passed_event_ms"])

    work = _normalize_time_col(m_df, "device_ms")[["device_ms"]].dropna().copy()
    work["device_ms"] = work["device_ms"].astype(float)
    work = work.sort_values("device_ms").reset_index(drop=True)

    dt = work["device_ms"].diff()
    # 「今のdt」を平均に含めないため shift(1)
    mu = dt.shift(1).rolling(window=window, min_periods=1).mean()
    r = dt / mu

    # ヒステリシス
    is_not_passed_state = False
    cnt_cut = 0
    cnt_cont = 0
    is_not_passed_list: list[bool] = []
    passed_event_ms: list[float | None] = []

    prev_t = float(work.loc[0, "device_ms"])
    prev_mu = float(mu.iloc[0]) if pd.notna(mu.iloc[0]) else None

    for i in range(len(work)):
        t = float(work.loc[i, "device_ms"])
        ri = r.iloc[i]

        if pd.isna(ri) or not math.isfinite(float(ri)):
            # 最初の行などは状態を変えない
            passed_event_ms.append(None)
            is_not_passed_list.append(is_not_passed_state)
            prev_t = t
            prev_mu = float(mu.iloc[i]) if pd.notna(mu.iloc[i]) else prev_mu
            continue

        # cut側
        if float(ri) > r_cut:
            cnt_cut += 1
            cnt_cont = 0
        # cont側
        elif float(ri) < r_cont:
            cnt_cont += 1
            cnt_cut = 0
        else:
            cnt_cut = 0
            cnt_cont = 0

        transitioned_to_passed = False
        if cnt_cut >= max(1, confirm_k):
            if is_not_passed_state:
                is_not_passed_state = False
                transitioned_to_passed = True
            cnt_cut = 0
        elif cnt_cont >= max(1, confirm_k):
            is_not_passed_state = True
            cnt_cont = 0

        # 「passed(=False) になった瞬間」に擬似pイベント時刻を作る
        if transitioned_to_passed:
            mui = float(mu.iloc[i]) if pd.notna(mu.iloc[i]) else prev_mu
            if mui is None or (not math.isfinite(float(mui))) or mui <= 0:
                boundary = t
            else:
                boundary = prev_t + mui * float(r_cut)
                # 安全に区間内へ
                boundary = max(prev_t, min(boundary, t))
            passed_event_ms.append(float(boundary))
        else:
            passed_event_ms.append(None)

        is_not_passed_list.append(is_not_passed_state)
        prev_t = t
        prev_mu = float(mu.iloc[i]) if pd.notna(mu.iloc[i]) else prev_mu

    out = pd.DataFrame(
        {
            "device_ms": work["device_ms"].astype(float),
            "dt_ms": dt.astype(float),
            "mu_ms": mu.astype(float),
            "r": r.astype(float),
            "is_not_passed": pd.Series(is_not_passed_list, dtype="boolean"),
            "passed_event_ms": passed_event_ms,
        }
    )
    return out


def a11_k_and_m_to_sound_on_off_adaptive(
    df: pd.DataFrame,
    *,
    window: int = 20,
    r_cut: float = 2.0,
    r_cont: float = 1.5,
    confirm_k: int = 2,
) -> pd.DataFrame:
    """
    `a05_k_and_m_to_sound_on_off()` の70ms固定版を、Δt/移動平均（比率r）+ヒステリシス版に置き換える。

    入力は `device_ms, mk, k, m` を想定（`01_emmit.ipynb` の useful_df と同等）。
    返り値は `device_ms, value(1/0), note_num`。
    """
    if df.empty:
        return pd.DataFrame(columns=["device_ms", "value", "note_num"])

    work = _normalize_time_col(df, "device_ms").copy()
    if "mk" not in work.columns:
        raise KeyError("df must have 'mk' column")
    for col in ("k", "m"):
        if col not in work.columns:
            work[col] = 0

    work["device_ms"] = work["device_ms"].astype(float)
    work = work.sort_values(["device_ms"], kind="mergesort").reset_index(drop=True)

    # mギャップから passed(p) を合成（a05の仕組みを維持するため）
    m_only = work[work["mk"] == "m"][["device_ms"]].copy()
    flags = a10_m_gaps_to_passed_flags(
        m_only,
        window=window,
        r_cut=r_cut,
        r_cont=r_cont,
        confirm_k=confirm_k,
    )
    p_times = flags["passed_event_ms"].dropna().astype(float).tolist()
    if p_times:
        p_df = pd.DataFrame({"device_ms": p_times, "mk": "p"})
        # 既存列に合わせて0埋め
        for col in work.columns:
            if col not in p_df.columns:
                p_df[col] = 0
        p_df = p_df[work.columns]
        work = pd.concat([work, p_df], ignore_index=True)
        # 同時刻は mk='p' を先に処理
        work["_mk_prio"] = (work["mk"] != "p").astype(int)
        work = (
            work.sort_values(["device_ms", "_mk_prio"], kind="mergesort")
            .drop(columns="_mk_prio")
            .reset_index(drop=True)
        )

    current_note = 0
    past_note = 0
    scrPulseEvent = False
    isPassed = False
    last_bow_dir: int | None = None

    stateMachine = "OFF"
    eventFlag_c1 = False
    eventFlag_c2 = False
    eventFlag_c_c2 = False

    s_df = pd.DataFrame(columns=["device_ms", "value", "note_num"])

    for _, row in work.iterrows():
        mk = row["mk"]
        if mk == "k":
            try:
                current_note = int(row["k"])
            except Exception:
                current_note = 0
        elif mk == "m":
            m_code: int | None = None
            try:
                m_code = int(row.get("m", 0))
            except Exception:
                m_code = None

            # 弓の更新は 1/2（up/down）のみ。click(3)などは弓パルス扱いしない。
            if m_code in (1, 2):
                scrPulseEvent = True
                # 反転（up <-> down）した瞬間は必ず発音を切る。
                if last_bow_dir is not None and m_code != last_bow_dir:
                    isPassed = True
                last_bow_dir = m_code
        elif mk == "p":
            isPassed = True

        # 親遷移
        if stateMachine == "OFF":
            if current_note != 0 and scrPulseEvent is True:
                stateMachine = "ON"  # C1
                eventFlag_c1 = True
        elif stateMachine == "ON":
            if current_note == 0 or isPassed is True:
                stateMachine = "OFF"  # C2
                eventFlag_c2 = True

        # 子遷移（ノート変更）
        if current_note != past_note and past_note != 0:
            eventFlag_c_c2 = True

        # 出力
        t = float(row["device_ms"])
        if eventFlag_c1 is True:
            s_df = pd.concat(
                [s_df, pd.DataFrame([[t, 1, current_note]], columns=s_df.columns)],
                ignore_index=True,
            )
        elif eventFlag_c2 is True:
            s_df = pd.concat(
                [s_df, pd.DataFrame([[t, 0, past_note]], columns=s_df.columns)],
                ignore_index=True,
            )
        elif eventFlag_c_c2 is True:
            s_df = pd.concat(
                [s_df, pd.DataFrame([[t, 0, past_note]], columns=s_df.columns)],
                ignore_index=True,
            )
            s_df = pd.concat(
                [s_df, pd.DataFrame([[t, 1, current_note]], columns=s_df.columns)],
                ignore_index=True,
            )

        # 次へ
        past_note = current_note
        isPassed = False
        scrPulseEvent = False
        eventFlag_c1 = False
        eventFlag_c2 = False
        eventFlag_c_c2 = False

    return s_df


def a12_sound_on_off_to_note_intervals_list(
    sound_on_off_df: pd.DataFrame,
    *,
    file_name: str | None = None,
) -> list[dict[str, Any]]:
    """
    `device_ms, value(1/0), note_num` のイベント列から、ノート区間リストへ変換する。
    """
    if sound_on_off_df.empty:
        return []

    df = _normalize_time_col(sound_on_off_df, "device_ms").copy()
    df = df.dropna(subset=["device_ms", "value"]).copy()
    df["device_ms"] = df["device_ms"].astype(float)
    df = df.sort_values("device_ms").reset_index(drop=True)

    active_start_by_note: dict[int, float] = {}
    intervals: list[tuple[float, float, int]] = []
    last_time = float(df["device_ms"].max())

    for _, row in df.iterrows():
        t = float(row["device_ms"])
        note_num = 0 if pd.isna(row.get("note_num")) else int(row["note_num"])
        is_on = float(row["value"]) > 0

        if is_on:
            if note_num in active_start_by_note:
                intervals.append((active_start_by_note[note_num], t, note_num))
            active_start_by_note[note_num] = t
        else:
            start = active_start_by_note.pop(note_num, None)
            if start is not None and t >= start:
                intervals.append((start, t, note_num))

    for note_num, start in active_start_by_note.items():
        if last_time >= start:
            intervals.append((start, last_time, note_num))

    out: list[dict[str, Any]] = []
    for start, end, note_num in intervals:
        out.append(
            {
                "file": file_name,
                "note_num": int(note_num),
                "start_ms": float(start),
                "end_ms": float(end),
            }
        )
    return out


def a13_isolate_notes_from_csv(
    csv_path: str | Path,
    *,
    window: int = 20,
    r_cut: float = 2.0,
    r_cont: float = 1.5,
    confirm_k: int = 2,
) -> list[dict[str, Any]]:
    """
    1CSV -> note interval list（保存はしない）。

    NOTE: csv_dir を回す責務は notebook 側に寄せたいので、
    `m_df/k_df` を直接受け取る `a13_isolate_notes_from_mk_dfs` が本体。
    """
    p = Path(csv_path)
    raw = pd.read_csv(p)
    raw = a00_time_stamp_normalize(raw)
    m_raw, k_raw = a01_split_by_mk(raw)
    k_df = a02_k_RAW_to_notenum(k_raw.copy())
    m_df = a03_m_RAW_to_m(m_raw.copy())
    return a13_isolate_notes_from_mk_dfs(
        m_df,
        k_df,
        file_name=p.name,
        window=window,
        r_cut=r_cut,
        r_cont=r_cont,
        confirm_k=confirm_k,
    )


def a13_isolate_notes_from_mk_dfs(
    m_df: pd.DataFrame,
    k_df: pd.DataFrame,
    *,
    file_name: str = "(df)",
    window: int = 20,
    r_cut: float = 2.0,
    r_cont: float = 1.5,
    confirm_k: int = 2,
) -> list[dict[str, Any]]:
    """`m_df/k_df`（a01/a02/a03 後）から note interval list を作る。

    想定入力:
    - `k_df`: `device_ms, k`（MIDI note, 0=無音）
    - `m_df`: `device_ms, m`（mイベント。値自体は a11 側で扱う）
    """
    if m_df.empty or k_df.empty:
        return []

    useful_k_df = k_df.copy()
    useful_k_df["mk"] = "k"
    useful_k_df["m"] = 0
    useful_m_df = m_df.copy()
    useful_m_df["mk"] = "m"
    useful_m_df["k"] = 0
    useful_df = pd.concat([useful_k_df, useful_m_df], ignore_index=True)
    useful_df = useful_df.sort_values(["device_ms"], kind="mergesort").reset_index(drop=True)

    sound_on_off_df = a11_k_and_m_to_sound_on_off_adaptive(
        useful_df,
        window=window,
        r_cut=r_cut,
        r_cont=r_cont,
        confirm_k=confirm_k,
    )
    return a12_sound_on_off_to_note_intervals_list(sound_on_off_df, file_name=file_name)


def a14_isolate_notes_from_csv_dir(
    csv_dir: str | Path,
    *,
    pattern: str = "*.csv",
    window: int = 20,
    r_cut: float = 2.0,
    r_cont: float = 1.5,
    confirm_k: int = 2,
) -> list[dict[str, Any]]:
    """
    ディレクトリ直下のCSVのみを対象に、note interval list を結合して返す。

    NOTE: csv_dir を回す責務は notebook 側に寄せる想定。
    互換のため残すが、新規コードでは notebook 側で `Path.glob` して
    `a13_isolate_notes_from_csv` または `a13_isolate_notes_from_mk_dfs` を呼ぶ。
    """
    d = Path(csv_dir)
    paths = sorted([p for p in d.glob(pattern) if p.is_file()])
    all_intervals: list[dict[str, Any]] = []
    for p in paths:
        all_intervals.extend(
            a13_isolate_notes_from_csv(
                p,
                window=window,
                r_cut=r_cut,
                r_cont=r_cont,
                confirm_k=confirm_k,
            )
        )
    return all_intervals


def a15_load_events_for_csv(
    csv_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    1つのCSVから、kイベント・mイベント・sound_on_offイベントをまとめて返す。

    - k_events: device_ms, note_num
    - m_events: device_ms, m (ノート番号に置換済み)
    - on_off_events: device_ms, value(1/0), note_num
    """
    p = Path(csv_path)
    raw = pd.read_csv(p)
    raw = a00_time_stamp_normalize(raw)
    m_raw, k_raw = a01_split_by_mk(raw)
    k_df = a02_k_RAW_to_notenum(k_raw.copy())
    m_df = a03_m_RAW_to_m(m_raw.copy())

    # k側: device_ms, note_num
    k_events = k_df.rename(columns={"k": "note_num"})[["device_ms", "note_num"]].copy()

    # m側: a04でノート番号に置換してから device_ms, m
    m_noted = a04_m_to_noted_m(m_df, k_df)
    m_events = m_noted.rename(columns={"m": "note_num"})[["device_ms", "note_num"]].copy()

    # sound_on_off: a11で生成
    useful_k_df = k_df.copy()
    useful_k_df["mk"] = "k"
    useful_k_df["m"] = 0
    useful_m_df = m_df.copy()
    useful_m_df["mk"] = "m"
    useful_m_df["k"] = 0
    useful_df = pd.concat([useful_k_df, useful_m_df], ignore_index=True)
    useful_df = useful_df.sort_values(["device_ms"], kind="mergesort").reset_index(drop=True)

    on_off_df = a11_k_and_m_to_sound_on_off_adaptive(useful_df)
    on_off_events = on_off_df.rename(columns={"note_num": "note_num"})[["device_ms", "value", "note_num"]].copy()

    return k_events, m_events, on_off_events


def a16_split_m_events_into_notes(
    m_df: pd.DataFrame,
    k_df: pd.DataFrame,
    *,
    window: int = 20,
    r_cut: float = 2.0,
    r_cont: float = 1.5,
    confirm_k: int = 2,
) -> pd.DataFrame:
    """
    m_event を「note_num 変化 / bow 方向反転(1<->2) / r=Δt/μ ヒステリシス」のORで
    クラスタリングし、各クラスタ先頭で ON、末尾で OFF を立てた on_off 互換 DataFrame を返す。

    返り値の列は `device_ms, value(0/1), note_num`（既存 a11/a15 の on_off_events と同形式）。

    NOTE:
    - bow 方向は `m_df` の生 `m` 列（1=up_bow, 2=down_bow, 3=click）を使う。click(3) は方向反転扱いしない。
    - クラスタの note_num は `a04_m_to_noted_m` 由来（直近 k で決まる）。0（無音）クラスタも出力する
      （フィルタしたければ呼び出し側で `note_num != 0` を抽出）。
    """
    if m_df is None or m_df.empty or k_df is None or k_df.empty:
        return pd.DataFrame(columns=["device_ms", "value", "note_num"])

    # 1. m に note_num を貼る（直近の k から）
    m_noted = a04_m_to_noted_m(m_df, k_df)
    if m_noted.empty:
        return pd.DataFrame(columns=["device_ms", "value", "note_num"])

    # 元の m_df から「生 m 値（1/2/3）」を時刻に紐付けるため merge_asof で揃える
    m_dir_src = _normalize_time_col(m_df, "device_ms")[["device_ms", "m"]].dropna(subset=["device_ms"]).copy()
    m_dir_src["device_ms"] = m_dir_src["device_ms"].astype(float)
    m_dir_src = m_dir_src.sort_values("device_ms").reset_index(drop=True)
    m_dir_src = m_dir_src.rename(columns={"m": "m_raw"})

    m_noted = m_noted.copy()
    m_noted["device_ms"] = m_noted["device_ms"].astype(float)
    m_noted = m_noted.sort_values("device_ms").reset_index(drop=True)

    walk = pd.merge_asof(
        m_noted[["device_ms", "m"]].rename(columns={"m": "note_num"}),
        m_dir_src,
        on="device_ms",
        direction="backward",
    )

    # 2. r ヒステリシスで passed 時刻を得る
    flags = a10_m_gaps_to_passed_flags(
        m_df,
        window=window,
        r_cut=r_cut,
        r_cont=r_cont,
        confirm_k=confirm_k,
    )
    passed_ms = (
        flags["passed_event_ms"].dropna().astype(float).tolist()
        if not flags.empty
        else []
    )
    passed_ms_sorted = sorted(passed_ms)

    # 3. 走査して新クラスタ判定
    events: list[tuple[float, int, int]] = []  # (device_ms, value, note_num)

    cluster_note: int | None = None
    cluster_dir: int | None = None  # 1 or 2 のときだけセット
    cluster_start_ms: float | None = None
    cluster_last_ms: float | None = None

    passed_idx = 0

    def emit_close(end_ms: float) -> None:
        nonlocal cluster_note, cluster_dir, cluster_start_ms, cluster_last_ms
        if cluster_note is None or cluster_start_ms is None:
            return
        events.append((float(cluster_start_ms), 1, int(cluster_note)))
        events.append((float(end_ms), 0, int(cluster_note)))
        cluster_note = None
        cluster_dir = None
        cluster_start_ms = None
        cluster_last_ms = None

    for _, row in walk.iterrows():
        t = float(row["device_ms"])
        try:
            note_num = int(row["note_num"]) if pd.notna(row["note_num"]) else 0
        except Exception:
            note_num = 0
        try:
            m_raw = int(row["m_raw"]) if pd.notna(row["m_raw"]) else 0
        except Exception:
            m_raw = 0
        m_dir = m_raw if m_raw in (1, 2) else None

        # 直前の m から t までに通過した passed 境界があれば、まず現クラスタを閉じる
        consumed_passed = False
        while passed_idx < len(passed_ms_sorted) and passed_ms_sorted[passed_idx] <= t:
            consumed_passed = True
            passed_idx += 1

        is_boundary = False
        if cluster_note is None:
            is_boundary = True
        else:
            if note_num != cluster_note:
                is_boundary = True
            elif m_dir is not None and cluster_dir is not None and m_dir != cluster_dir:
                is_boundary = True
            elif consumed_passed:
                is_boundary = True

        if is_boundary:
            if cluster_note is not None:
                emit_close(cluster_last_ms if cluster_last_ms is not None else t)
            cluster_note = note_num
            cluster_dir = m_dir
            cluster_start_ms = t
            cluster_last_ms = t
        else:
            cluster_last_ms = t
            if cluster_dir is None and m_dir is not None:
                cluster_dir = m_dir

    if cluster_note is not None:
        emit_close(cluster_last_ms if cluster_last_ms is not None else float(walk["device_ms"].max()))

    out = pd.DataFrame(events, columns=["device_ms", "value", "note_num"])
    return out


__all__ = [
    "a00_time_stamp_normalize",
    "a01_split_by_mk",
    "a02_k_RAW_to_notenum",
    "a03_m_RAW_to_m",
    "a04_m_to_noted_m",
    "a05_k_and_m_to_sound_on_off",
    "a10_m_gaps_to_passed_flags",
    "a11_k_and_m_to_sound_on_off_adaptive",
    "a12_sound_on_off_to_note_intervals_list",
    "a13_isolate_notes_from_csv",
    "a13_isolate_notes_from_mk_dfs",
    "a14_isolate_notes_from_csv_dir",
    "a15_load_events_for_csv",
    "a16_split_m_events_into_notes",
]
