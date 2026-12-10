"""Fignimble panel comparing observed D_KL and empirical circular convolution predictions vs 2R_c / xi."""

from pathlib import Path

import numpy as np
import pandas as pd

try:
    from style import COLOR_CARGO, COLOR_NEMATIC, COLOR_TOTAL
except ImportError:  # pragma: no cover
    from fignimble.style import COLOR_CARGO, COLOR_NEMATIC, COLOR_TOTAL

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False


ROOT = Path(__file__).resolve().parents[2]
CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/empirical_convolution_summary.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/empirical_convolution_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/empirical_convolution_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "empirical_convolution_summary.csv",
]


def _resolve_csv():
    return next((p for p in CSV_CANDIDATES if p.exists()), None)


def source_data(mode="dkl", show_common_06=False):
    csv_path = _resolve_csv()
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)


def draw(fig, mode="dkl", show_common_06=False):
    """Draw observed vs empirical circular convolution information metrics vs 2R_c / xi."""
    ax = fig.add_subplot(111)
    csv_path = _resolve_csv()
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\nempirical_convolution_summary.csv\nRun analysis/verify_empirical_convolution.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)
    dark = is_dark()
    total_col = "#F8FAFC" if dark else COLOR_TOTAL
    ref_col = "#bbbbbb" if dark else "#555555"
    bg_col = "black" if dark else "white"

    x = 2.0 * df["rc_over_xi"].to_numpy(dtype=float)
    ax.axvline(1.0, color=ref_col, linestyle="-.", alpha=0.7, zorder=1, label=r"$2R_c / \xi = 1$")
    ax.axhline(0.0, color="#888888", linestyle="-", alpha=0.45, zorder=1)

    if mode == "mismatch":
        specs = [
            (
                "KL_obs_vs_conv_size", "s", "--", total_col,
                r"$D_{\mathrm{KL}}(P_{\mathrm{cargo}} \parallel K_{\mathrm{emp}}(R_c)*\widetilde{P}_{\mathrm{MT}})$",
            ),
        ]
        if show_common_06:
            specs.append((
                "KL_obs_vs_conv_06um", "^", "-.", COLOR_NEMATIC,
                r"$D_{\mathrm{KL}}(P_{\mathrm{cargo}} \parallel K_{\mathrm{emp}}(0.63)*\widetilde{P}_{\mathrm{MT}})$",
            ))
            ylim = (-0.003, 0.075)
        else:
            ylim = (-0.0005, 0.022)
        ylabel = r"Residual $D_{\mathrm{KL}}(P_{\mathrm{cargo}} \parallel P_{\mathrm{conv}})$ [nats]"
        legend_loc = "upper left"
    else:
        specs = [
            ("D_KL_obs", "o", "-", COLOR_CARGO, r"$P_{\mathrm{cargo}}$ (Observed)"),
            ("D_KL_conv_size", "s", "--", total_col, r"$K_{\mathrm{emp}}(R_c) * \widetilde{P}_{\mathrm{MT}}$"),
        ]
        if show_common_06:
            specs.append((
                "D_KL_conv_06um", "^", "-.", COLOR_NEMATIC,
                r"$K_{\mathrm{emp}}(0.63\,\mu\mathrm{m}) * \widetilde{P}_{\mathrm{MT}}$",
            ))
        ylim = (-0.01, 0.34)
        ylabel = "KL Divergence [nats]"
        legend_loc = "upper right"

    for col, marker, ls, color, label in specs:
        y = df[col].to_numpy(dtype=float)
        lo_col, hi_col = f"{col}_ci_low", f"{col}_ci_high"
        yerr = None
        if lo_col in df.columns and hi_col in df.columns:
            lo = df[lo_col].to_numpy(dtype=float)
            hi = df[hi_col].to_numpy(dtype=float)
            yerr = [np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)]
        ax.errorbar(
            x, y, yerr=yerr, fmt=f"{marker}{ls}", color=color, ecolor=color,
            markersize=4.0, capsize=2.5, label=label, zorder=4,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.09, 7.2)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r"Dimensionless Cargo Diameter $2R_c / \xi$")
    ax.set_ylabel(ylabel)
    ax.legend(
        loc=legend_loc,
        framealpha=0.88,
        markerscale=0.85,
        handlelength=1.4,
        facecolor=bg_col,
    )


def draw_mismatch(fig, show_common_06=False):
    """Draw residual KL divergence D_KL(P_cargo || P_conv) vs 2R_c / xi."""
    draw(fig, mode="mismatch", show_common_06=show_common_06)
