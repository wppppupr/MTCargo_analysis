#!/usr/bin/env python3
"""
Generate a 1-page Supplementary Material composite figure showing directional
spatial orientation correlation curves C_par(r), C_iso(r), and C_perp(r) and
their individual exponential fits (a * exp(-r / xi)) over the 1/e decay
window for all 21 cleansed cargo-bead experiments.
"""

from __future__ import annotations

import string
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
NAS_FIG_DIR = Path("/Volumes/data/Sasaki/MTsingleBeads/figure/bg_angular_correlation")
LOCAL_FIG_DIR = REPO_ROOT / "figure" / "bg_angular_correlation"
FN_EXPORT_DIR = REPO_ROOT / "fignimble" / "exports" / "panels"

ROW_GROUPS = [
    "beads06um",
    "beads1um",
    "beads3um",
    "beads5um",
    "beads7um",
    "beads20um",
]

SERIES_SPECS = [
    ("par", "c_par", "#0284C7", "o", r"$C_{\parallel}(r)$"),
    ("iso", "c_iso", "#117733", "s", r"$C_{\mathrm{iso}}(r)$"),
    ("perp", "c_perp", "#EA580C", "^", r"$C_{\perp}(r)$"),
]


def _resolve_fig_dir() -> Path:
    req = "bg_angular_correlation_anisotropy_exp_curves.csv"
    if (NAS_FIG_DIR / req).exists():
        return NAS_FIG_DIR
    if (LOCAL_FIG_DIR / req).exists():
        return LOCAL_FIG_DIR
    return NAS_FIG_DIR if NAS_FIG_DIR.parent.exists() else LOCAL_FIG_DIR


def _configure_style() -> None:
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _fmt_diam(d_um: float) -> str:
    return f"{d_um:.2f}" if d_um < 10.0 else f"{d_um:.1f}"


def _draw_summary_card(ax: plt.Axes, df_sum: pd.DataFrame) -> None:
    ax.set_axis_off()
    sp = df_sum[df_sum["bead_name"] == "pooled"]
    if sp.empty:
        return
    r0 = sp.iloc[0]
    n_exp = int(r0["n_experiments"])
    lines = [
        f"Pooled Summary (N = {n_exp})",
        "",
        rf"$\xi_{{\parallel}} = {r0['xi_par_mean']:.2f} \pm {r0['xi_par_sd']:.2f}\;\mu\mathrm{{m}}$",
        rf"$\xi_{{\mathrm{{iso}}}} = {r0['xi_iso_mean']:.2f} \pm {r0['xi_iso_sd']:.2f}\;\mu\mathrm{{m}}$",
        rf"$\xi_{{\perp}} = {r0['xi_perp_mean']:.2f} \pm {r0['xi_perp_sd']:.2f}\;\mu\mathrm{{m}}$",
        rf"$\xi_{{\parallel}} / \xi_{{\perp}} = {r0['ratio_mean']:.2f} \pm {r0['ratio_sd']:.2f}$",
        "",
        r"Fit: $C(r) = a\,e^{-r/\xi}$",
        r"Window: $C(r) \geq C_{\mathrm{peak}}/e$",
        r"Sector: $\pm 15^\circ$ around $\theta_{\mathrm{nem}}(t)$",
    ]
    ax.text(
        0.5, 0.5, "\n".join(lines),
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=6.2, linespacing=1.45, color="#1F2937",
        bbox=dict(
            boxstyle="round,pad=0.55",
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            linewidth=0.75,
        ),
    )


def main() -> None:
    fig_dir = _resolve_fig_dir()
    exp_csv = fig_dir / "bg_angular_correlation_anisotropy_per_experiment.csv"
    cur_csv = fig_dir / "bg_angular_correlation_anisotropy_exp_curves.csv"
    sum_csv = fig_dir / "bg_angular_correlation_anisotropy_summary.csv"

    df_exp = pd.read_csv(exp_csv)
    df_cur = pd.read_csv(cur_csv)
    df_sum = pd.read_csv(sum_csv)

    _configure_style()

    n_rows, n_cols = 6, 4
    x_max = 10.0
    y_min, y_max = 2.5e-2, 1.35

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(7.5, 9.5),
        sharex=False,
        sharey=False,
    )

    letters = iter(string.ascii_lowercase)
    bottom_active_row = {0: 5, 1: 5, 2: 5, 3: 3}

    for r_idx, bname in enumerate(ROW_GROUPS):
        sub_exps = (
            df_exp[df_exp["bead_name"] == bname]
            .sort_values("exp_dir")
            .reset_index(drop=True)
        )
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            if c_idx >= len(sub_exps):
                if (r_idx, c_idx) == (5, 3):
                    _draw_summary_card(ax, df_sum)
                else:
                    ax.set_axis_off()
                continue

            meta = sub_exps.iloc[c_idx]
            exp_dir = str(meta["exp_dir"])
            d_um = float(meta["diameter_um"])
            letter = next(letters)

            cur = (
                df_cur[(df_cur["bead_name"] == bname) & (df_cur["exp_dir"] == exp_dir)]
                .sort_values("distance_um")
            )
            r_vals = cur["distance_um"].to_numpy(dtype=float)

            ax.axhline(
                1.0 / np.e, color="#666666", linestyle="-.",
                linewidth=0.7, alpha=0.65, zorder=1,
            )

            for key, prefix, col, marker, _ in SERIES_SPECS:
                m = cur[f"{prefix}_mean"].to_numpy(dtype=float)
                s = cur[f"{prefix}_sem"].to_numpy(dtype=float)
                mask = np.isfinite(m) & (r_vals <= x_max) & (m > 1e-3)
                if np.any(mask):
                    lo = np.clip(m[mask] - s[mask], 1e-3, None)
                    hi = np.clip(m[mask] + s[mask], 1e-3, None)
                    ax.fill_between(
                        r_vals[mask], lo, hi,
                        color=col, alpha=0.14, edgecolor="none", zorder=2,
                    )
                    ax.plot(
                        r_vals[mask], m[mask],
                        marker=marker, linestyle="none",
                        markersize=2.1, markevery=2,
                        markeredgewidth=0.0, color=col, zorder=4,
                    )

                xi_val = float(meta[f"xi_{key}_um"])
                amp_val = float(meta[f"xi_{key}_amp"])
                fmin = float(meta[f"xi_{key}_fit_min_um"])
                fmax = float(meta[f"xi_{key}_fit_max_um"])

                if np.isfinite(xi_val) and np.isfinite(amp_val) and xi_val > 0:
                    if np.isfinite(fmin) and np.isfinite(fmax) and fmax > fmin:
                        r_sol = np.linspace(fmin, min(fmax, x_max), 80)
                        y_sol = amp_val * np.exp(-r_sol / xi_val)
                        v_sol = y_sol >= y_min * 0.85
                        if np.any(v_sol):
                            ax.plot(
                                r_sol[v_sol], y_sol[v_sol],
                                color=col, linestyle="-", linewidth=1.15,
                                alpha=0.95, zorder=5,
                            )
                        if fmax < x_max:
                            r_ext = np.linspace(fmax, x_max, 80)
                            y_ext = amp_val * np.exp(-r_ext / xi_val)
                            v_ext = y_ext >= y_min * 0.95
                            if np.any(v_ext):
                                ax.plot(
                                    r_ext[v_ext], y_ext[v_ext],
                                    color=col, linestyle="--", linewidth=0.65,
                                    alpha=0.45, zorder=3,
                                )

            ax.set_yscale("log")
            ax.set_xlim(0.0, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_xticks([0, 5, 10])
            ax.set_yticks([0.1, 1.0])
            ax.yaxis.set_minor_formatter(NullFormatter())

            if c_idx == 0:
                ax.set_yticklabels(["0.1", "1"])
            else:
                ax.set_yticklabels([])

            if r_idx == bottom_active_row[c_idx]:
                ax.set_xticklabels(["0", "5", "10"])
                ax.set_xlabel(r"Distance $r$ [$\mu\mathrm{m}$]", labelpad=2.5)
            else:
                ax.set_xticklabels([])

            ax.set_title(
                rf"({letter}) {_fmt_diam(d_um)} $\mu\mathrm{{m}}$ · {exp_dir}",
                loc="left", fontsize=6.8, pad=3.0,
            )

            # In-panel fit readout (bottom-left, clear below all curves)
            readouts = [
                ("par", "#0284C7", r"\parallel", 0.22),
                ("iso", "#117733", r"\mathrm{iso}", 0.125),
                ("perp", "#EA580C", r"\perp", 0.03),
            ]
            for key, col, sym, ypos in readouts:
                xi_v = float(meta[f"xi_{key}_um"])
                r2_v = float(meta[f"xi_{key}_r2_log"])
                ax.text(
                    0.03, ypos,
                    rf"$\xi_{{{sym}}}={xi_v:.1f}$ ($R^2={r2_v:.2f}$)",
                    transform=ax.transAxes,
                    ha="left", va="bottom",
                    fontsize=5.4, color=col,
                    bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.25),
                    zorder=6,
                )

    fig.supylabel(r"Orientation Correlation $C(r)$", x=0.015, fontsize=8.5)

    # Ordered column-first so Row 1 shows C(r) data series and Row 2 shows fit/cutoff lines
    legend_handles = [
        Line2D([0], [0], color="#0284C7", marker="o", linestyle="none", markersize=4.0, label=r"$C_{\parallel}(r)$"),
        Line2D([0], [0], color="#374151", linestyle="-", linewidth=1.25, label=r"Exp. fit ($\geq 1/e$ window)"),
        Line2D([0], [0], color="#117733", marker="s", linestyle="none", markersize=4.0, label=r"$C_{\mathrm{iso}}(r)$"),
        Line2D([0], [0], color="#6B7280", linestyle="--", linewidth=0.85, alpha=0.7, label=r"Fit extrapolation ($< 1/e$)"),
        Line2D([0], [0], color="#EA580C", marker="^", linestyle="none", markersize=4.2, label=r"$C_{\perp}(r)$"),
        Line2D([0], [0], color="#666666", linestyle="-.", linewidth=0.85, alpha=0.8, label=r"$1/e$ cutoff"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.992),
        ncol=3,
        frameon=False,
        fontsize=7.2,
        columnspacing=1.5,
        handletextpad=0.5,
        handlelength=1.8,
    )

    fig.subplots_adjust(
        left=0.075, right=0.985,
        bottom=0.048, top=0.915,
        wspace=0.14, hspace=0.36,
    )

    out_targets = []
    if NAS_FIG_DIR.parent.exists():
        NAS_FIG_DIR.mkdir(parents=True, exist_ok=True)
        out_targets.append(NAS_FIG_DIR / "fig_sm_xi_anisotropy_all_experiments.pdf")
        out_targets.append(NAS_FIG_DIR / "fig_sm_xi_anisotropy_all_experiments.png")
    else:
        LOCAL_FIG_DIR.mkdir(parents=True, exist_ok=True)
        out_targets.append(LOCAL_FIG_DIR / "fig_sm_xi_anisotropy_all_experiments.pdf")
        out_targets.append(LOCAL_FIG_DIR / "fig_sm_xi_anisotropy_all_experiments.png")

    FN_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_targets.append(FN_EXPORT_DIR / "fig_sm_xi_anisotropy_all_experiments.pdf")

    for target in out_targets:
        if target.suffix == ".png":
            fig.savefig(target, dpi=300)
        else:
            fig.savefig(target)
        print(f"Saved: {target}")

    plt.close(fig)


if __name__ == "__main__":
    main()
