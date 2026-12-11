"""Box + beeswarm plot of per-particle rotational diffusion D_r across cargo diameters."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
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


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def _beeswarm_offsets(
    vals: np.ndarray,
    dx_min: float = 0.075,
    dy_min: float = 0.048,
    max_abs_x: float = 0.25,
) -> np.ndarray:
    """Greedy deterministic horizontal jitter that prevents marker overlap."""
    n = len(vals)
    offs = np.zeros(n, dtype=float)
    if n <= 1:
        return offs
    order = np.argsort(vals)
    placed: list[tuple[float, float]] = []
    cand_x = [0.0]
    for step in range(1, 12):
        cand_x.extend((step * dx_min * 0.55, -step * dx_min * 0.55))

    for idx in order:
        y = float(vals[idx])
        chosen = 0.0
        for cx in cand_x:
            if abs(cx) > max_abs_x:
                continue
            if all(abs(y - py) >= dy_min or abs(cx - px) >= dx_min for px, py in placed):
                chosen = cx
                break
        offs[idx] = chosen
        placed.append((chosen, y))
    return offs


def source_data(fit_window="4_40s", yscale="linear", ylim=None, show_median=True):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path).sort_values(["diameter_um", "unique_particle_id"]).reset_index(drop=True)


def draw(fig, fit_window="4_40s", yscale="linear", ylim=None, show_median=True):
    """Draw boxplot + beeswarm of MSAD-derived rotational diffusion D_r per bead diameter."""
    if yscale not in ("linear", "log"):
        raise ValueError(f"Unknown yscale: {yscale!r} (expected 'linear' or 'log')")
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

    dark = is_dark()
    edge_col = "white" if dark else "#222222"
    ref_col = "#bbbbbb" if dark else "#555555"

    if yscale == "linear":
        ax.axhline(0.0, color="#888888", linestyle="-", alpha=0.35, zorder=1)

    all_vals = df[col_y].dropna().to_numpy(dtype=float)
    if yscale == "log":
        all_vals = all_vals[all_vals > 0.0]
    pooled_med = float(np.median(all_vals)) if len(all_vals) > 0 else np.nan
    if show_median and np.isfinite(pooled_med):
        ax.axhline(pooled_med, color=ref_col, linestyle="--", alpha=0.65, zorder=1)
        lbl_y = 1.35 if yscale == "log" else 1.18
        ax.text(
            -0.38, lbl_y,
            rf"Pooled median: ${pooled_med:.2f}\;\mathrm{{rad}}^2/\mathrm{{s}}$",
            ha="left", va="top", color=ref_col, zorder=5,
        )

    xtick_pos = []
    xtick_lbls = []
    for cat_idx, (d_um, grp) in enumerate(df.groupby("diameter_um", sort=True)):
        bname = str(grp["bead_name"].iloc[0])
        color, marker = get_bead_style(d_um=d_um, bead_name=bname)
        vals = grp[col_y].dropna().to_numpy(dtype=float)
        if yscale == "log":
            vals = vals[vals > 0.0]
        if len(vals) == 0:
            continue

        x0 = float(cat_idx)
        xtick_pos.append(x0)
        xtick_lbls.append(_fmt_diam(d_um))

        ax.boxplot(
            [vals],
            positions=[x0],
            widths=0.52,
            whis=1.5,
            showfliers=False,
            patch_artist=True,
            manage_ticks=False,
            boxprops=dict(
                facecolor=to_rgba(color, 0.25 if not dark else 0.35),
                edgecolor=to_rgba(color, 0.9),
                zorder=2,
            ),
            whiskerprops=dict(color=color, alpha=0.85, zorder=2),
            capprops=dict(color=color, alpha=0.85, zorder=2),
            medianprops=dict(color=edge_col, zorder=5),
        )

        y_coord = np.log10(vals) if yscale == "log" else vals
        dy_tol = 0.085 if yscale == "log" else 0.052
        x_offs = _beeswarm_offsets(y_coord, dx_min=0.08, dy_min=dy_tol, max_abs_x=0.25)

        for xv, yv in zip(x0 + x_offs, vals):
            ax.plot(
                float(xv), float(yv),
                linestyle="none",
                marker=marker,
                markersize=4.3,
                markerfacecolor=color,
                markeredgecolor=edge_col,
                alpha=0.92,
                zorder=4,
            )

    ax.set_xticks(xtick_pos)
    ax.set_xticklabels(xtick_lbls)
    ax.set_xlim(-0.55, max(len(xtick_pos) - 0.45, 0.55))

    if yscale == "log":
        ax.set_yscale("log")
        ax.set_ylim(*(tuple(ylim) if ylim is not None else (1e-2, 2.0)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(*(tuple(ylim) if ylim is not None else (0.0, 1.28)))

    ax.set_xlabel(r"Cargo Diameter $2R_c$ [$\mu\mathrm{m}$]")
    ax.set_ylabel(r"Rotational Diffusion $D_r$ [$\mathrm{rad}^2/\mathrm{s}$]")
