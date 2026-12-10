"""Ensemble-averaged directional correlation curves C_iso(r), C_par(r), and C_perp(r)."""

from pathlib import Path
import numpy as np
import pandas as pd
from style import COLOR_MT

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False


ROOT = Path(__file__).resolve().parent.parent.parent
CURVES_CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_curves.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_curves.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_curves.csv"),
    ROOT / "figure" / "bg_angular_correlation" / "bg_angular_correlation_anisotropy_curves.csv",
]
SUMMARY_CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_summary.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_summary.csv"),
    ROOT / "figure" / "bg_angular_correlation" / "bg_angular_correlation_anisotropy_summary.csv",
]


def _resolve_csv(candidates: list[Path]) -> Path | None:
    return next((p for p in candidates if p.exists()), None)


def source_data():
    csv_path = _resolve_csv(CURVES_CSV_CANDIDATES)
    if csv_path is None:
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    return df[df["bead_name"] == "pooled"].sort_values("distance_um").reset_index(drop=True)


def draw(fig):
    """Draw ensemble-averaged C_par(r), C_iso(r), and C_perp(r) across all 21 experiments."""
    ax = fig.add_subplot(111)
    csv_path = _resolve_csv(CURVES_CSV_CANDIDATES)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\nbg_angular_correlation_anisotropy_curves.csv\nRun analysis/calc_xi_anisotropy.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path)
    sub = df[df["bead_name"] == "pooled"].sort_values("distance_um").reset_index(drop=True)
    if sub.empty:
        ax.text(0.5, 0.5, "Missing pooled row in curves CSV", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    sum_path = _resolve_csv(SUMMARY_CSV_CANDIDATES)
    xi_vals = {}
    if sum_path is not None:
        df_s = pd.read_csv(sum_path)
        sp = df_s[df_s["bead_name"] == "pooled"]
        if not sp.empty:
            r0 = sp.iloc[0]
            xi_vals = {
                "c_par": float(r0["xi_par_mean"]),
                "c_iso": float(r0["xi_iso_mean"]),
                "c_perp": float(r0["xi_perp_mean"]),
            }

    dark = is_dark()
    c_par = "#7DD3FC" if dark else "#0284C7"
    c_perp = "#FDBA74" if dark else "#EA580C"
    c_iso = "#6EE7B7" if dark else COLOR_MT
    bg_col = "black" if dark else "white"
    ref_col = "#bbbbbb" if dark else "#555555"

    r = sub["distance_um"].to_numpy(dtype=float)

    def _lbl(prefix: str, sym: str) -> str:
        if prefix in xi_vals and np.isfinite(xi_vals[prefix]):
            return rf"${sym}(r)$ ($\xi_{{{prefix.split('_')[1]}}} = {xi_vals[prefix]:.1f}\,\mu\mathrm{{m}}$)"
        return rf"${sym}(r)$"

    specs = [
        ("c_par", c_par, "o", _lbl("c_par", r"C_{\parallel}")),
        ("c_iso", c_iso, "s", _lbl("c_iso", r"C_{\mathrm{iso}}")),
        ("c_perp", c_perp, "^", _lbl("c_perp", r"C_{\perp}")),
    ]

    ax.axhline(1.0 / np.e, color=ref_col, linestyle="-.", alpha=0.7, zorder=1, label=r"$1/e$")
    for prefix, col, marker, label in specs:
        m = sub[f"{prefix}_mean"].to_numpy(dtype=float)
        s = sub[f"{prefix}_sem"].to_numpy(dtype=float)
        pos = np.isfinite(m) & (m > 1e-3)
        lo_clip = np.clip(m[pos] - s[pos], 1e-3, None)
        yerr = [np.maximum(0.0, m[pos] - lo_clip), np.maximum(0.0, s[pos])]
        ax.errorbar(
            r[pos], m[pos], yerr=yerr, fmt="none",
            ecolor=col, capsize=2.0, errorevery=2, alpha=0.8, zorder=3,
        )
        ax.plot(
            r[pos], m[pos], marker=marker, linestyle="none",
            markersize=3.2, markevery=2, color=col, label=label, zorder=4,
        )

    ax.set_yscale("log")
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(2.5e-2, 1.15)
    ax.set_xlabel(r"Distance $r$ [$\mu\mathrm{m}$]")
    ax.set_ylabel(r"Orientation Correlation $C(r)$")
    ax.legend(loc="lower left", framealpha=0.88, handlelength=1.5, facecolor=bg_col)
