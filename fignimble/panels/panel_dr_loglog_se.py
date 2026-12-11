"""Log-log comparison of MSAD rotational diffusion D_r vs thermal Stokes-Einstein prediction."""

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
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/msd/dr_per_particle.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/msd/dr_per_particle.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/msd/dr_per_particle.csv"),
    ROOT / "figure" / "msd" / "dr_per_particle.csv",
]

WINDOW_COL = {
    "4_40s": "Dr_4_40s_rad2_s",
    "4_100s": "Dr_4_100s_rad2_s",
    "4_300s": "Dr_4_300s_rad2_s",
}

# Thermal Stokes-Einstein factor in water at 25 C: k_B T / (8 pi eta) = 0.1838 um^3/s
SE_FACTOR_UM3_S = 0.1838


def _log_beeswarm_offsets(
    log10_y: np.ndarray,
    dx_log: float = 0.042,
    dy_log: float = 0.12,
    max_abs_x: float = 0.095,
) -> np.ndarray:
    """Deterministic log-x beeswarm offsets preventing point overlap."""
    n = len(log10_y)
    offs = np.zeros(n, dtype=float)
    if n <= 1:
        return offs
    order = np.argsort(log10_y)
    placed: list[tuple[float, float]] = []
    cand_x = [0.0]
    for step in range(1, 10):
        cand_x.extend((step * dx_log * 0.55, -step * dx_log * 0.55))

    for idx in order:
        yv = float(log10_y[idx])
        chosen = 0.0
        for cx in cand_x:
            if abs(cx) > max_abs_x:
                continue
            if all(abs(yv - py) >= dy_log or abs(cx - px) >= dx_log for px, py in placed):
                chosen = cx
                break
        offs[idx] = chosen
        placed.append((chosen, yv))
    return offs


def source_data(fit_window="4_40s", compact=False, show_legend=True):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path).sort_values(["diameter_um", "unique_particle_id"]).reset_index(drop=True)


def draw(fig, fit_window="4_40s", compact=False, show_legend=True):
    """Draw log-log D_r vs cargo diameter 2R_c against thermal Stokes-Einstein R_c^-3."""
    if fit_window not in WINDOW_COL:
        raise ValueError(f"Unknown fit_window: {fit_window!r} (expected {tuple(WINDOW_COL)})")

    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\ndr_per_particle.csv\nRun analysis/calc_dr_per_particle.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path).sort_values(["diameter_um", "unique_particle_id"]).reset_index(drop=True)
    col_y = WINDOW_COL[fit_window]
    df_pos = df[df[col_y] > 0.0].copy()

    dark = is_dark()
    edge_col = "white" if dark else "#222222"
    se_col = "#FDA4AF" if dark else "#BE123C"
    ref_col = "#CBD5E1" if dark else "#475569"
    bg_col = "black" if dark else "white"

    d_grid = np.geomspace(0.42, 28.0, 200)
    dr_se_grid = SE_FACTOR_UM3_S / ((d_grid / 2.0) ** 3)
    ax.plot(
        d_grid, dr_se_grid,
        color=se_col, linestyle="--", alpha=0.85, zorder=2,
        label=r"Thermal $D_r^{\mathrm{SE}} = \frac{k_B T}{8\pi\eta R_c^3}$",
    )

    pooled_med = float(df_pos[col_y].median())
    ax.axhline(
        pooled_med, color=ref_col, linestyle=":", alpha=0.75, zorder=1,
        label=rf"Active median (${pooled_med:.2f}\;\mathrm{{rad}}^2/\mathrm{{s}}$)",
    )

    ms_part = 2.8 if compact else 3.5
    ms_med = 4.2 if compact else 5.2

    for d_um, grp in df_pos.groupby("diameter_um", sort=True):
        bname = str(grp["bead_name"].iloc[0])
        color, marker = get_bead_style(d_um=d_um, bead_name=bname)
        vals = grp[col_y].to_numpy(dtype=float)

        offs = _log_beeswarm_offsets(np.log10(vals))
        xs = float(d_um) * (10.0 ** offs)
        ax.plot(
            xs, vals,
            linestyle="none", marker=marker, markersize=ms_part,
            markerfacecolor=color, markeredgecolor=edge_col,
            alpha=0.55, zorder=3,
        )

        med = float(np.median(vals))
        q25 = float(np.percentile(vals, 25))
        q75 = float(np.percentile(vals, 75))
        ax.errorbar(
            float(d_um), med,
            yerr=[[max(0.0, med - q25)], [max(0.0, q75 - med)]],
            fmt=marker, color=color, ecolor=edge_col,
            markersize=ms_med, markeredgecolor=edge_col, capsize=2.2, zorder=5,
        )

    if not compact:
        dr_se_20 = SE_FACTOR_UM3_S / (10.0 ** 3)
        dr_med_20 = float(df_pos[df_pos["bead_name"] == "beads20um"][col_y].median())
        ratio_20 = dr_med_20 / dr_se_20
        ax.annotate(
            "", xy=(20.0, dr_med_20 * 0.72), xytext=(20.0, dr_se_20 * 1.4),
            arrowprops=dict(arrowstyle="<->", color=se_col, lw=0.9),
            zorder=4,
        )
        ax.text(
            17.5, np.sqrt(dr_med_20 * dr_se_20),
            rf"${ratio_20 / 1000:.1f}\times 10^3$-fold",
            ha="right", va="center", color=se_col, zorder=5,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.42, 28.0)
    ax.set_ylim(1e-4, 15.0)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())

    if show_legend and not compact:
        handles = [
            Line2D([0], [0], color=se_col, linestyle="--", alpha=0.85,
                   label=r"Thermal $D_r^{\mathrm{SE}} \propto R_c^{-3}$"),
            Line2D([0], [0], color=ref_col, linestyle=":", alpha=0.75,
                   label=rf"Active median (${pooled_med:.2f}\;\mathrm{{rad}}^2/\mathrm{{s}}$)"),
            Line2D([0], [0], color="#7f7f7f", linestyle="none", marker="o", markersize=ms_med,
                   markeredgecolor=edge_col, label="Exp. median ± IQR (all $n=64$)"),
        ]
        ax.legend(
            handles=handles,
            loc="lower left",
            frameon=False,
            handlelength=1.4,
            handletextpad=0.4,
            labelspacing=0.3,
            facecolor=bg_col,
        )

    if compact:
        ax.set_xlabel(r"$2R_c$ [$\mu\mathrm{m}$]")
        ax.set_ylabel(r"$D_r$ [$\mathrm{rad}^2/\mathrm{s}$]")
    else:
        ax.set_xlabel(r"Cargo Diameter $2R_c$ [$\mu\mathrm{m}$]")
        ax.set_ylabel(r"Rotational Diffusion $D_r$ [$\mathrm{rad}^2/\mathrm{s}$]")
