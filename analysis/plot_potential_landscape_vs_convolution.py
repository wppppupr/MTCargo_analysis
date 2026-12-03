#!/usr/bin/env python3
"""
plot_potential_landscape_vs_convolution.py

Compute and compare the dimensionless effective potential (log-probability ratio relative
to isotropic) of the microtubule landscape vs. observed cargo motion:
  U_MT(theta)    = -ln(P_MT(theta) / P_iso)
  U_cargo(theta) = -ln(P_cargo(theta) / P_iso)

Outputs (NAS-first CSVs; preview figure mirrored locally & to NAS):
  - figure/per_point_v_dot_u/effective_potential_landscape_vs_cargo_curves_B36.csv
  - figure/per_point_v_dot_u/effective_potential_landscape_vs_cargo_summary.csv
  - figure/per_point_v_dot_u/effective_potential_landscape_vs_cargo.{png,svg}
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGNIMBLE_DIR = REPO_ROOT / "fignimble"
if str(FIGNIMBLE_DIR) not in sys.path:
    sys.path.insert(0, str(FIGNIMBLE_DIR))

from panels.panel_potential_cargo_theta import draw_on_ax as draw_cargo_theta_on_ax
from panels.panel_potential_depth_mt_vs_cargo import draw_on_ax as draw_depth_on_ax
from panels.panel_potential_mt_landscape import draw_on_ax as draw_mt_landscape_on_ax
from panels.panel_potential_retention_norm import draw_on_ax as draw_retention_on_ax

NAS_ROOTS = [
    Path("/Volumes/data/Sasaki/MTsingleBeads"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads"),
]
CURVES_CSV_CANDIDATES = [
    p / "figure" / "per_point_v_dot_u" / "empirical_convolution_curves_B36.csv"
    for p in NAS_ROOTS
] + [REPO_ROOT / "figure" / "per_point_v_dot_u" / "empirical_convolution_curves_B36.csv"]

ORDER_BEADS = ["beads06um", "beads1um", "beads3um", "beads7um", "beads5um", "beads20um"]


def _resolve_input_csv() -> Path:
    return next((p for p in CURVES_CSV_CANDIDATES if p.exists()), CURVES_CSV_CANDIDATES[-1])


def _resolve_csv_out_dir() -> Path:
    for root in NAS_ROOTS:
        if root.exists():
            return root / "figure" / "per_point_v_dot_u"
    return REPO_ROOT / "figure" / "per_point_v_dot_u"


def _resolve_fig_out_dirs() -> List[Path]:
    dirs = [REPO_ROOT / "figure" / "per_point_v_dot_u"]
    for root in NAS_ROOTS:
        if root.exists():
            dirs.append(root / "figure" / "per_point_v_dot_u")
    return list(dict.fromkeys(dirs))


def fmt_diam(d: float) -> str:
    val = float(d)
    if abs(val - 5.0) < 0.05:
        return "5.0"
    if abs(val - 20.0) < 0.5:
        return "20"
    return f"{val:.2f}"


def setup_matplotlib() -> None:
    """Match fignimble/style.py and analysis/export_panels.py formatting."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "lines.linewidth": 0.9,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def pdf_to_potential(pdf: np.ndarray, p_iso: np.ndarray) -> np.ndarray:
    arr = np.asarray(pdf, dtype=float)
    iso = np.asarray(p_iso, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(arr > 0.0, -np.log(arr / iso), np.nan)


def well_depth_stats(
    theta_deg: np.ndarray,
    u_val: np.ndarray,
    u_ci_lo: np.ndarray | None = None,
    u_ci_hi: np.ndarray | None = None,
) -> Tuple[float, float, float, float, float]:
    """Compute dimensionless well depth Delta U = U_tail (|theta| >= 170) - U_0 (|theta| <= 10)."""
    m0 = np.abs(theta_deg) <= 10.0
    mt = np.abs(theta_deg) >= 170.0
    u0 = float(np.mean(u_val[m0]))
    ut = float(np.mean(u_val[mt]))
    du = ut - u0
    if u_ci_lo is not None and u_ci_hi is not None:
        du_lo = float(np.mean(u_ci_lo[mt]) - np.mean(u_ci_hi[m0]))
        du_hi = float(np.mean(u_ci_hi[mt]) - np.mean(u_ci_lo[m0]))
    else:
        du_lo = np.nan
        du_hi = np.nan
    return du, u0, ut, du_lo, du_hi


def prepare_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    in_csv = _resolve_input_csv()
    df = pd.read_csv(in_csv)
    curves_frames: List[pd.DataFrame] = []
    summary_rows: List[Dict] = []

    for b in ORDER_BEADS:
        sub = df[df["bead_name"] == b].sort_values("theta_deg").copy()
        p_iso = sub["p_iso"].to_numpy(dtype=float)
        th = sub["theta_deg"].to_numpy(dtype=float)

        sub["U_mt"] = pdf_to_potential(sub["pdf_mt"].to_numpy(dtype=float), p_iso)
        sub["U_cargo"] = pdf_to_potential(sub["pdf_cargo"].to_numpy(dtype=float), p_iso)
        sub["U_cargo_ci_lo"] = pdf_to_potential(sub["pdf_cargo_ci_high"].to_numpy(dtype=float), p_iso)
        sub["U_cargo_ci_hi"] = pdf_to_potential(sub["pdf_cargo_ci_low"].to_numpy(dtype=float), p_iso)

        du_mt, u0_mt, ut_mt, _, _ = well_depth_stats(th, sub["U_mt"].to_numpy(dtype=float))
        du_cargo, u0_cargo, ut_cargo, du_cargo_lo, du_cargo_hi = well_depth_stats(
            th,
            sub["U_cargo"].to_numpy(dtype=float),
            sub["U_cargo_ci_lo"].to_numpy(dtype=float),
            sub["U_cargo_ci_hi"].to_numpy(dtype=float),
        )

        diam = float(sub["diameter_um"].iloc[0])
        rc_xi = float(sub["rc_over_xi"].iloc[0])
        keep_cols = [
            "bead_name", "diameter_um", "rc_over_xi", "bin_idx", "theta_rad", "theta_deg",
            "p_iso", "pdf_mt", "pdf_cargo", "pdf_cargo_ci_low", "pdf_cargo_ci_high",
            "U_mt", "U_cargo", "U_cargo_ci_lo", "U_cargo_ci_hi",
        ]
        curves_frames.append(sub[keep_cols])

        summary_rows.append({
            "bead_name": b,
            "diameter_um": diam,
            "diam_label": f"{fmt_diam(diam)} µm",
            "rc_over_xi": rc_xi,
            "U_mt_0": u0_mt,
            "U_mt_tail": ut_mt,
            "dU_mt": du_mt,
            "U_cargo_0": u0_cargo,
            "U_cargo_tail": ut_cargo,
            "dU_cargo": du_cargo,
            "dU_cargo_ci_lo": du_cargo_lo,
            "dU_cargo_ci_hi": du_cargo_hi,
        })

    df_curves = pd.concat(curves_frames, ignore_index=True)
    summary = pd.DataFrame(summary_rows).sort_values("rc_over_xi").reset_index(drop=True)
    du_mt_0 = float(summary.loc[summary["bead_name"] == "beads06um", "dU_mt"].iloc[0])
    du_cargo_0 = float(summary.loc[summary["bead_name"] == "beads06um", "dU_cargo"].iloc[0])
    summary["dU_mt_norm"] = summary["dU_mt"] / du_mt_0
    summary["dU_cargo_norm"] = summary["dU_cargo"] / du_cargo_0
    summary["dU_cargo_norm_ci_lo"] = summary["dU_cargo_ci_lo"] / du_cargo_0
    summary["dU_cargo_norm_ci_hi"] = summary["dU_cargo_ci_hi"] / du_cargo_0
    summary["retention_gap"] = summary["dU_mt_norm"] - summary["dU_cargo_norm"]
    return df_curves, summary


def make_figure(df_curves: pd.DataFrame, summary: pd.DataFrame) -> None:
    setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4), dpi=300)

    draw_mt_landscape_on_ax(axes[0, 0], df_curves)
    draw_cargo_theta_on_ax(axes[0, 1], df_curves)
    draw_depth_on_ax(axes[1, 0], summary)
    draw_retention_on_ax(axes[1, 1], summary)

    panel_labels = ["(a)", "(b)", "(c)", "(d)"]
    for ax, lbl in zip(axes.flat, panel_labels):
        ax.text(-0.15, 1.04, lbl, transform=ax.transAxes, fontweight="bold", va="bottom", ha="right")

    fig.tight_layout()
    for out_dir in _resolve_fig_out_dirs():
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "effective_potential_landscape_vs_cargo.png", dpi=300, bbox_inches="tight")
        fig.savefig(out_dir / "effective_potential_landscape_vs_cargo.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df_curves, summary = prepare_data()

    csv_dir = _resolve_csv_out_dir()
    csv_dir.mkdir(parents=True, exist_ok=True)
    curves_csv = csv_dir / "effective_potential_landscape_vs_cargo_curves_B36.csv"
    summary_csv = csv_dir / "effective_potential_landscape_vs_cargo_summary.csv"
    df_curves.to_csv(curves_csv, index=False)
    summary.to_csv(summary_csv, index=False)

    cols = [
        "bead_name", "diameter_um", "rc_over_xi",
        "dU_mt", "dU_cargo", "dU_mt_norm", "dU_cargo_norm", "retention_gap",
    ]
    print("=== Dimensionless Effective Potential Summary ===")
    print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    make_figure(df_curves, summary)
    print(f"Saved CSVs: {curves_csv}, {summary_csv}")
    for d in _resolve_fig_out_dirs():
        print(f"Saved figs: {d / 'effective_potential_landscape_vs_cargo.png'}")


if __name__ == "__main__":
    main()
