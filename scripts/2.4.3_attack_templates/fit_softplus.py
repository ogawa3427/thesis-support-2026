#!/usr/bin/env python3
"""2.4.3: クラス平均カーブへの softplus フィット（σ 含む最小二乗）。

手指定2直線 `data/real_violin/annotations/two_lines.json` の p1/p2 を初期値に、
5クラス平均 `output/class_means.json` へ softplus_blend を当てはめる。
σ（丸め幅 ms）も curve_fit の自由パラメータとしてクラス平均との RMSE を最小化する。

元: projects/dataAnalysis/fit_52A_softplus.py（merged 5クラス版）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]

from build_class_means import SHARPNESS_LABELS, default_out_dir


def _publish_to_thesis(fig_path):
    """writing/figures があれば本文の図を直接更新（公開版クローンでは自動スキップ）。"""
    from pathlib import Path
    import shutil
    p = Path(fig_path)
    figdir = next((b / 'writing' / 'figures' for b in p.resolve().parents
                   if (b / 'writing' / 'figures').is_dir()), None)
    if figdir is not None:
        shutil.copy2(p, figdir / p.name)
        print(f'thesis figure updated -> {figdir / p.name}')


HERE = Path(__file__).resolve().parent
SCRIPTS_ROOT = HERE.parent
ANNO_DIR = SCRIPTS_ROOT.parent / "data" / "real_violin" / "annotations"

P0_FIXED = [0.0, 0.0]
DEFAULT_SIGMA_MS = 10.0
X_LO_MS = -150.0
X_HI_MS = 500.0

SHARPNESS_OVERLAY_COLORS = ["#22c55e", "#84cc16", "#2563eb", "#f97316", "#e63946"]

# two_lines.json のキーは旧コード(pA/A/S/D/pD)のまま（アノテーションデータは非対象）。
# 表示用の日本語クラス名からアノテーションキーへの変換。
SHARPNESS_TO_ANNOTATION_KEY = {
    "極鈍": "pD",
    "鈍": "D",
    "普": "S",
    "鋭": "A",
    "極鋭": "pA",
}


def default_two_lines_path() -> Path:
    return ANNO_DIR / "two_lines.json"


def default_class_means_path(out_dir: Path) -> Path:
    return out_dir / "class_means.json"


def default_softplus_out_path(out_dir: Path) -> Path:
    return out_dir / "softplus_fits.json"


def _stable_softplus(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(x > 30.0, x, np.log1p(np.exp(np.minimum(x, 30.0))))


def softplus_blend(t_arr: np.ndarray, p0, p1, p2, sigma: float) -> np.ndarray:
    t0, y0 = float(p0[0]), float(p0[1])
    t1, y1 = float(p1[0]), float(p1[1])
    t2, y2 = float(p2[0]), float(p2[1])
    s1 = (y1 - y0) / (t1 - t0) if abs(t1 - t0) > 1e-6 else 0.0
    s2 = (y2 - y1) / (t2 - t1) if abs(t2 - t1) > 1e-6 else 0.0
    sig = max(float(sigma), 0.01)
    x = (np.asarray(t_arr, dtype=float) - t1) / sig
    return y0 + s1 * (np.asarray(t_arr, dtype=float) - t0) + (s2 - s1) * sig * _stable_softplus(x)


def piecewise_linear(t_arr: np.ndarray, p0, p1, p2) -> np.ndarray:
    t0, y0 = float(p0[0]), float(p0[1])
    t1, y1 = float(p1[0]), float(p1[1])
    t2, y2 = float(p2[0]), float(p2[1])
    t_arr = np.asarray(t_arr, dtype=float)
    return np.where(
        t_arr <= t1,
        y0 + (y1 - y0) / max(abs(t1 - t0), 1e-6) * (t_arr - t0),
        y1 + (y2 - y1) / max(abs(t2 - t1), 1e-6) * (t_arr - t1),
    )


def softplus_model_onset0(t, dt01, y1, dt12, y2, sigma):
    """curve_fit 用。p0=(0,0) 固定。dt01/dt12 で t1<t2 を保証。"""
    t0, y0 = 0.0, 0.0
    t1 = abs(dt01)
    sig = max(abs(sigma), 0.01)
    s1 = y1 / max(t1, 1e-6)
    s2 = (y2 - y1) / max(abs(dt12), 1e-6)
    x = (t - t1) / sig
    sp = _stable_softplus(x)
    return y0 + s1 * (t - t0) + (s2 - s1) * sig * sp


def rmse(y_hat: np.ndarray, y_ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_hat - y_ref) ** 2)))


def _series_from_class(class_entry: dict) -> tuple[np.ndarray, np.ndarray]:
    t_all = np.array(class_entry.get("time_ms") or [], dtype=float)
    y_all = np.array(
        [np.nan if v is None else float(v) for v in (class_entry.get("curr") or [])],
        dtype=float,
    )
    valid = np.isfinite(y_all)
    return t_all[valid], y_all[valid]


def _manual_entry(two_lines: dict, name: str) -> dict | None:
    raw = two_lines.get(SHARPNESS_TO_ANNOTATION_KEY.get(name, name))
    if not isinstance(raw, dict) or not raw.get("p1") or not raw.get("p2"):
        return None
    return {
        "p0": P0_FIXED.copy(),
        "p1": [float(raw["p1"][0]), float(raw["p1"][1])],
        "p2": [float(raw["p2"][0]), float(raw["p2"][1])],
        "reviewed": bool(raw.get("reviewed")),
    }


def fit_one_class(
    manual: dict,
    t_ms: np.ndarray,
    y_mean: np.ndarray,
    *,
    sigma_init: float = DEFAULT_SIGMA_MS,
) -> dict | None:
    p0 = P0_FIXED.copy()
    p1 = manual["p1"]
    p2 = manual["p2"]

    t_lo = max(float(t_ms.min()), min(p0[0], p1[0], p2[0]) - 20.0)
    t_hi = min(float(t_ms.max()), max(p0[0], p1[0], p2[0]) + 40.0)
    mask = (t_ms >= t_lo) & (t_ms <= t_hi)
    if mask.sum() < 8:
        return None

    t_seg = t_ms[mask].astype(float)
    y_seg = y_mean[mask].astype(float)

    dt01_0 = max(float(p1[0]) - float(p0[0]), 3.0)
    dt12_0 = max(float(p2[0]) - float(p1[0]), 20.0)
    dt12_hi = max(600.0, dt12_0 + 50.0)
    y_hi = max(35.0, float(np.nanmax(y_seg)) + 5.0, float(p1[1]) + 1.0, float(p2[1]) + 1.0)
    y_lo = min(-25.0, float(np.nanmin(y_seg)) - 5.0, float(p1[1]) - 1.0, float(p2[1]) - 1.0)

    p_init = (dt01_0, float(p1[1]), min(dt12_0, dt12_hi - 1), float(p2[1]), float(sigma_init))
    lower = (2.0, y_lo, 15.0, y_lo, 0.5)
    upper = (120.0, y_hi, dt12_hi, y_hi, 80.0)

    try:
        popt, _ = curve_fit(
            softplus_model_onset0,
            t_seg,
            y_seg,
            p0=p_init,
            bounds=(lower, upper),
            maxfev=20000,
        )
    except (RuntimeError, ValueError):
        return None

    dt01, y1, dt12, y2, sigma = map(float, popt)
    p0_f = P0_FIXED.copy()
    p1_f = [round(abs(dt01), 1), round(y1, 2)]
    p2_f = [round(abs(dt01) + abs(dt12), 1), round(y2, 2)]
    sig_f = max(abs(sigma), 0.5)

    y_hat = softplus_blend(t_seg, p0_f, p1_f, p2_f, sig_f)
    y_lin = piecewise_linear(t_seg, p0_f, p1_f, p2_f)
    y_man = piecewise_linear(t_seg, p0, manual["p1"], manual["p2"])

    return {
        "p0": p0_f,
        "p1": p1_f,
        "p2": p2_f,
        "sigma_ms": round(sig_f, 1),
        "manual_p0": p0,
        "manual_p1": [round(float(manual["p1"][0]), 1), round(float(manual["p1"][1]), 2)],
        "manual_p2": [round(float(manual["p2"][0]), 1), round(float(manual["p2"][1]), 2)],
        "rmse": round(rmse(y_hat, y_seg), 3),
        "rmse_linear": round(rmse(y_lin, y_seg), 3),
        "rmse_manual_linear": round(rmse(y_man, y_seg), 3),
        "fit_t_lo_ms": round(float(t_lo), 1),
        "fit_t_hi_ms": round(float(t_hi), 1),
        "n_points": int(mask.sum()),
        "manual_reviewed": bool(manual.get("reviewed")),
    }


def fit_softplus_all(
    *,
    out_dir: Path | None = None,
    two_lines_path: Path | None = None,
    class_means_path: Path | None = None,
    require_reviewed: bool = False,
) -> dict[str, dict]:
    out_dir = (out_dir or default_out_dir()).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    class_means_path = class_means_path or default_class_means_path(out_dir)
    if not class_means_path.is_file():
        raise FileNotFoundError(f"No {class_means_path}. Run build_class_means.py first.")

    two_lines_path = two_lines_path or default_two_lines_path()
    if not two_lines_path.is_file():
        raise FileNotFoundError(f"No {two_lines_path}.")

    means = json.loads(class_means_path.read_text(encoding="utf-8"))
    classes = means.get("classes") or {}
    two_lines = json.loads(two_lines_path.read_text(encoding="utf-8"))
    print(f"two_lines: {two_lines_path}")
    print(f"class_means: {class_means_path}")

    results: dict[str, dict] = {}
    for name in SHARPNESS_LABELS:
        class_entry = classes.get(name) or {}
        if not class_entry.get("count"):
            continue
        manual = _manual_entry(two_lines, name)
        if manual is None:
            print(f"skip {name}: no manual two_lines entry")
            continue
        if require_reviewed and not manual.get("reviewed"):
            print(f"skip {name}: not reviewed")
            continue
        t_ms, y_mean = _series_from_class(class_entry)
        fit = fit_one_class(manual, t_ms, y_mean)
        if fit is not None:
            results[name] = fit
            print(f"  {name}: sigma={fit['sigma_ms']} ms, RMSE={fit['rmse']:.3f} dB")

    out_path = default_softplus_out_path(out_dir)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Fitted {len(results)} / {len(SHARPNESS_LABELS)} classes")
    print(f"Wrote {out_path}")
    return results


def plot_softplus_grid(
    *,
    out_dir: Path | None = None,
    class_means_path: Path | None = None,
    fits: dict[str, dict] | None = None,
    save_path: Path | None = None,
) -> Path:
    out_dir = (out_dir or default_out_dir()).resolve()
    class_means_path = class_means_path or default_class_means_path(out_dir)
    if fits is None:
        fits = json.loads(default_softplus_out_path(out_dir).read_text(encoding="utf-8"))

    means = json.loads(class_means_path.read_text(encoding="utf-8"))
    classes = means.get("classes") or {}

    names = [n for n in SHARPNESS_LABELS if n in fits]
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8), squeeze=False)
    fig.suptitle(
        "Class mean (green) / manual 2-line (gray) / softplus fit (orange)",
        fontsize=11,
    )

    for i, name in enumerate(names):
        ax = axes[0][i]
        fit = fits[name]
        entry = classes.get(name) or {}
        t_ms, y_mean = _series_from_class(entry)
        p0, p1, p2 = fit["p0"], fit["p1"], fit["p2"]
        sig = fit["sigma_ms"]
        mp0, mp1, mp2 = fit.get("manual_p0", p0), fit.get("manual_p1", p1), fit.get("manual_p2", p2)

        t_lo = fit.get("fit_t_lo_ms", X_LO_MS)
        t_hi = fit.get("fit_t_hi_ms", X_HI_MS)
        t_dense = np.linspace(t_lo, t_hi, 400)
        t_fit = np.linspace(max(0.0, t_lo), t_hi, 400)

        ax.plot(t_ms, y_mean, color="#4ade80", lw=1.2, alpha=0.75, label="mean")
        ax.plot(
            t_dense,
            piecewise_linear(t_dense, mp0, mp1, mp2),
            color="#888",
            lw=1.2,
            ls="--",
            label="manual 2-line",
        )
        ax.plot(
            t_fit,
            softplus_blend(t_fit, p0, p1, p2, sig),
            color="#f97316",
            lw=2.0,
            label=f"softplus σ={sig:.0f}",
        )
        ax.axvline(0, color="#7ee787", ls=":", lw=0.8, alpha=0.6)
        ax.set_title(f"{name}\nRMSE={fit['rmse']:.2f} dB", fontsize=8)
        ax.set_xlim(t_lo, t_hi)
        if i == 0:
            ax.legend(fontsize=6, loc="lower right")

    for j in range(len(names), 5):
        axes[0][j].axis("off")

    fig.tight_layout()
    save_path = save_path or (out_dir / "softplus_fits_grid.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {save_path}")
    return save_path


def plot_softplus_overlay(
    *,
    out_dir: Path | None = None,
    fits: dict[str, dict] | None = None,
    save_path: Path | None = None,
    t_hi_ms: float = 500.0,
) -> Path:
    out_dir = (out_dir or default_out_dir()).resolve()
    if fits is None:
        fits = json.loads(default_softplus_out_path(out_dir).read_text(encoding="utf-8"))

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    max_t = 0.0
    for asd, color in zip(SHARPNESS_LABELS, SHARPNESS_OVERLAY_COLORS):
        if asd not in fits:
            continue
        fit = fits[asd]
        p0, p1, p2 = fit["p0"], fit["p1"], fit["p2"]
        sig = fit["sigma_ms"]
        t_end = float(p2[0])
        max_t = max(max_t, t_end)
        t_fit = np.linspace(0.0, t_end, 400)
        ax.plot(
            t_fit,
            softplus_blend(t_fit, p0, p1, p2, sig),
            color=color,
            lw=2.2,
            label=f"{asd} (σ={sig:.0f} ms)",
        )

    ax.set_xlim(0.0, min(max_t * 1.02, t_hi_ms))
    ax.axvline(0, color="#aaa", ls=":", lw=0.9, alpha=0.7)
    ax.axhline(0, color="#aaa", ls=":", lw=0.7, alpha=0.5)
    ax.set_xlabel("time from onset [ms]")
    ax.set_ylabel("dB (onset=0)")
    ax.set_title("Softplus attack templates (5 classes, 01+11 merged)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    save_path = save_path or (out_dir / "softplus_fits_overlay.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    _publish_to_thesis(save_path)
    plt.close(fig)
    print(f"Wrote {save_path}")
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--two-lines", type=Path, default=None)
    parser.add_argument("--class-means", type=Path, default=None)
    parser.add_argument("--require-reviewed", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    fits = fit_softplus_all(
        out_dir=args.out_dir,
        two_lines_path=args.two_lines,
        class_means_path=args.class_means,
        require_reviewed=args.require_reviewed,
    )
    if not args.no_plot and fits:
        out_dir = (args.out_dir or default_out_dir()).resolve()
        plot_softplus_grid(
            out_dir=out_dir,
            class_means_path=args.class_means,
            fits=fits,
        )
        plot_softplus_overlay(out_dir=out_dir, fits=fits)


if __name__ == "__main__":
    main()
