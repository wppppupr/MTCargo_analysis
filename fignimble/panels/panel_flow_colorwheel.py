"""Customizable cyclic flow-direction color wheel panel (replacement for wheel_flow.pdf)."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.patheffects as pe
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False


def draw(
    fig,
    cmap: str = "twilight_shifted",
    r_inner: float = 0,
    angle_offset_deg: float = 0.0,
    clockwise: bool = False,
    alpha: float = 1.0,
    show_labels: bool = False,
    label_mode: str = "rad",
    show_arrows: bool = False,
    show_border: bool = False,
    border_color: str | None = None,
    bg_circle: bool = False,
    bg_alpha: float = 0.75,
    label_color: str | None = None,
    resolution: int = 512,
):
    """Draw a smooth, transparent cyclic directional color wheel with fine-tuning options."""
    if not (0.0 <= float(r_inner) < 0.98):
        raise ValueError(f"r_inner must be in [0, 0.98), got {r_inner!r}")
    if label_mode not in ("rad", "deg"):
        raise ValueError(f"Unknown label_mode: {label_mode!r} (expected 'rad' or 'deg')")

    dark = is_dark()
    fg = "#F8FAFC" if dark else "#111827"
    bg_col = "#0F172A" if dark else "white"
    bcol = fg if border_color is None else str(border_color)
    lcol = fg if label_color is None else str(label_color)
    lw_base = float(mpl.rcParams.get("lines.linewidth", 1.5))

    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.patch.set_alpha(0.0)
    ax.set_aspect("equal")
    ax.set_axis_off()

    lim = 1.68 if show_labels else 1.06
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)

    if bg_circle:
        ax.add_patch(
            Circle(
                (0.0, 0.0),
                radius=1.62 if show_labels else 1.04,
                facecolor=bg_col,
                edgecolor="none",
                alpha=float(bg_alpha),
                zorder=0,
            )
        )

    res = max(int(resolution), 64)
    coords = np.linspace(-1.0, 1.0, res, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.hypot(xx, yy)
    theta = np.arctan2(yy, xx)
    if clockwise:
        theta = -theta
    theta = theta - np.deg2rad(float(angle_offset_deg))
    t_norm = np.mod(theta, 2.0 * np.pi) / (2.0 * np.pi)

    cm = mpl.colormaps[cmap]
    rgba = cm(t_norm).astype(np.float32)

    feather = 3.0 / float(res)
    outer_mask = np.clip((1.0 - rr) / feather + 0.5, 0.0, 1.0)
    if float(r_inner) > 0.0:
        inner_mask = np.clip((rr - float(r_inner)) / feather + 0.5, 0.0, 1.0)
        annulus_mask = outer_mask * inner_mask
    else:
        annulus_mask = outer_mask
    rgba[..., 3] = (annulus_mask * float(np.clip(alpha, 0.0, 1.0))).astype(np.float32)

    ax.imshow(rgba, extent=[-1.0, 1.0, -1.0, 1.0], origin="lower", interpolation="bilinear", zorder=2)

    if show_border:
        lw_border = max(0.5, 0.5 * lw_base)
        ax.add_patch(
            Circle((0.0, 0.0), radius=1.0, facecolor="none", edgecolor=bcol, linewidth=lw_border, zorder=4)
        )
        if float(r_inner) > 0.0:
            ax.add_patch(
                Circle((0.0, 0.0), radius=float(r_inner), facecolor="none", edgecolor=bcol, linewidth=lw_border, zorder=4)
            )

    r_start = min(0.08, 0.16 * float(r_inner)) if float(r_inner) > 0.0 else 0.08
    r_end = max(0.50, 0.80 * float(r_inner)) if float(r_inner) > 0.25 else 0.54
    if show_arrows:
        halo = [pe.withStroke(linewidth=1.5 * lw_base, foreground=bg_col)]
        for deg in (0.0, 90.0, 180.0, 270.0):
            ang = np.deg2rad(deg)
            ang_col = -ang if clockwise else ang
            ang_col = ang_col - np.deg2rad(float(angle_offset_deg))
            t_val = float(np.mod(ang_col, 2.0 * np.pi) / (2.0 * np.pi))
            col = cm(t_val)
            x0, y0 = r_start * float(np.cos(ang)), r_start * float(np.sin(ang))
            x1, y1 = r_end * float(np.cos(ang)), r_end * float(np.sin(ang))
            arr = FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=7.5,
                facecolor=col,
                edgecolor=col,
                shrinkA=0,
                shrinkB=0,
                zorder=5,
            )
            arr.set_path_effects(halo)
            ax.add_patch(arr)

    if show_labels:
        lbl_map = (
            [(0.0, r"$0$"), (90.0, r"$\pi/2$"), (180.0, r"$\pi$"), (270.0, r"$-\pi/2$")]
            if label_mode == "rad"
            else [(0.0, r"$0^\circ$"), (90.0, r"$90^\circ$"), (180.0, r"$180^\circ$"), (270.0, r"$270^\circ$")]
        )
        r_txt = 1.28
        for deg, txt in lbl_map:
            ang = np.deg2rad(deg)
            tx, ty = r_txt * float(np.cos(ang)), r_txt * float(np.sin(ang))
            ax.text(
                tx,
                ty,
                txt,
                ha="center",
                va="center",
                color=lcol,
                path_effects=[pe.withStroke(linewidth=1.8, foreground=bg_col)],
                zorder=6,
            )
