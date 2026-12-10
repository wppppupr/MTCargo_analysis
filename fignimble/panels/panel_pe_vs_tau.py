"""Lag-time-dependent macroscopic effective Peclet number Pe_eff(tau) vs lag time tau."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

try:
    from style import get_bead_style
except ImportError:  # pragma: no cover
    from fignimble.style import get_bead_style

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/pe_eff_vs_tau_summary.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/pe_eff_vs_tau_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/pe_eff_vs_tau_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "pe_eff_vs_tau_summary.csv",
]
MARKER_INDICES = [0, 1, 3, 5, 9, 14, 21, 31, 45, 60, 74]


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def source_data(
    xscale="log",
    xlim=None,
    yscale="linear",
    ylim=None,
    show_band=True,
    show_legend=True,
):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path).sort_values(["diameter_um", "lag_time_s"]).reset_index(drop=True)


def draw(
    fig,
    xscale="log",
    xlim=None,
    yscale="linear",
    ylim=None,
    show_band=True,
    show_legend=True,
):
    """Draw Green-Kubo macroscopic effective Peclet number Pe_eff(tau) vs lag time tau."""
    if xscale not in ("log", "linear"):
        raise ValueError(f"Unknown xscale: {xscale!r} (expected 'log' or 'linear')")
    if yscale not in ("log", "linear"):
        raise ValueError(f"Unknown yscale: {yscale!r} (expected 'log' or 'linear')")

    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\npe_eff_vs_tau_summary.csv\nRun analysis/calc_pe_eff.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path).sort_values(["diameter_um", "lag_time_s"]).reset_index(drop=True)

    dark = is_dark()
    edge_col = "white" if dark else "#222222"
    ref_col = "#bbbbbb" if dark else "#555555"
    bg_col = "black" if dark else "white"
    guide_col = "#CBD5E1" if dark else "#334155"

    if yscale == "linear":
        ax.axhline(0.0, color="#888888", linestyle="-", alpha=0.35, zorder=1)
    ax.axhline(1.0, color=ref_col, linestyle="-.", alpha=0.75, zorder=1)

    handles = []
    for d_um, grp in df.groupby("diameter_um", sort=True):
        grp = grp.sort_values("lag_time_s").reset_index(drop=True)
        bname = str(grp["bead_name"].iloc[0])
        color, marker = get_bead_style(d_um=d_um, bead_name=bname)

        tau = grp["lag_time_s"].to_numpy(dtype=float)
        pe = grp["pe_eff"].to_numpy(dtype=float)
        p16 = grp["pe_eff_p16"].to_numpy(dtype=float) if "pe_eff_p16" in grp.columns else pe
        p84 = grp["pe_eff_p84"].to_numpy(dtype=float) if "pe_eff_p84" in grp.columns else pe

        if yscale == "log":
            valid = np.isfinite(pe) & (pe > 1e-3)
        else:
            valid = np.isfinite(pe)

        if not np.any(valid):
            continue

        t_v = tau[valid]
        y_v = pe[valid]
        lo_v = p16[valid]
        hi_v = p84[valid]

        if show_band:
            lo_floor = 1e-2 if yscale == "log" else 0.0
            ax.fill_between(
                t_v,
                np.clip(lo_v, lo_floor, None),
                np.maximum(lo_floor, hi_v),
                color=color, alpha=0.14, edgecolor="none", zorder=2,
            )

        ax.plot(t_v, y_v, linestyle="-", color=color, alpha=0.9, zorder=3)

        idx_valid = np.where(valid)[0]
        m_pos = [idx for idx in MARKER_INDICES if idx in set(idx_valid.tolist())]
        if m_pos:
            ax.plot(
                tau[m_pos], pe[m_pos],
                linestyle="none", marker=marker, markersize=4.2,
                markerfacecolor=color, markeredgecolor=edge_col, zorder=4,
            )

        handles.append(
            Line2D(
                [0], [0], color=color, linestyle="-",
                marker=marker, markersize=4.2,
                markerfacecolor=color, markeredgecolor=edge_col,
                label=rf"{_fmt_diam(d_um)} $\mu$m",
            )
        )

    if xscale == "log" and yscale == "log":
        tg = np.geomspace(12.0, 90.0, 80)
        yg = 2.05 * np.sqrt(tg / 12.0)
        ax.plot(tg, yg, linestyle="--", color=guide_col, alpha=0.8, zorder=2)
        handles.append(
            Line2D([0], [0], linestyle="--", color=guide_col, alpha=0.8, label=r"$\propto \tau^{1/2}$")
        )

    handles.append(
        Line2D([0], [0], color=ref_col, linestyle="-.", alpha=0.75, label=r"$\mathrm{Pe}_{\mathrm{eff}} = 1$")
    )

    if show_legend:
        ax.legend(
            handles=handles,
            loc="upper left",
            ncol=2,
            frameon=False,
            markerscale=0.85,
            handlelength=1.35,
            handletextpad=0.35,
            columnspacing=0.8,
            labelspacing=0.25,
            borderpad=0.1,
            facecolor=bg_col,
        )

    ax.set_xscale(xscale)
    if xlim is not None:
        ax.set_xlim(*tuple(xlim))
    elif xscale == "log":
        ax.set_xlim(3.5, 340.0)
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_xlim(0.0, 315.0)

    ax.set_yscale(yscale)
    if ylim is not None:
        ax.set_ylim(*tuple(ylim))
    elif yscale == "log":
        ax.set_ylim(0.03, 12.0)
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(-0.2, 7.8)

    ax.set_xlabel(r"Lag Time $\tau$ [s]")
    ax.set_ylabel(r"Effective Péclet Number $\mathrm{Pe}_{\mathrm{eff}}(\tau)$")
