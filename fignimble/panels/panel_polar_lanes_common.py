"""Shared Fignimble renderer for polar lane maps u_parallel = u . n_hat with magenta cargo overlay."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
import matplotlib.patheffects as pe
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False

ROOT = Path(__file__).resolve().parent.parent.parent
NPZ_DIRS = [
    ROOT / "figure" / "polar_lanes",
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/polar_lanes"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/polar_lanes"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/polar_lanes"),
]

_BRBG_RAW = mpl.colormaps["BrBG"]
POLAR_LANE_CMAP = ListedColormap(_BRBG_RAW(np.linspace(0.10, 0.90, 256)), name="BrBG_trimmed")
DIR_POS_COLOR = mpl.colors.to_hex(_BRBG_RAW(0.88))
DIR_NEG_COLOR = mpl.colors.to_hex(_BRBG_RAW(0.12))
CARGO_MAGENTA_RGB = (1.0, 0.0, 0.85)


def _resolve_npz(dataset: str) -> Path | None:
    fname = f"polar_lanes_{dataset}.npz"
    for d in NPZ_DIRS:
        p = d / fname
        if p.exists():
            return p
    return None


def _draw_scalebar(ax, x_right: float, y_bottom: float, length_um: float, bar_h: float, fg: str, bg: str) -> None:
    x0 = x_right - length_um
    ax.add_patch(
        Rectangle((x0, y_bottom - bar_h), length_um, bar_h, facecolor=fg, edgecolor=bg, zorder=6)
    )
    ax.text(
        x0 + 0.5 * length_um,
        y_bottom - 1.5 * bar_h,
        rf"{length_um:.0f} $\mu$m",
        ha="center",
        va="bottom",
        color=fg,
        bbox=dict(boxstyle="round,pad=0.12", facecolor=bg, edgecolor="none", alpha=0.8),
        zorder=7,
    )


def _draw_director_arrow(ax, theta_nem: float, fg: str, bg: str) -> None:
    lw_base = float(mpl.rcParams.get("lines.linewidth", 1.5))
    ax.add_patch(
        FancyBboxPatch(
            (9.0, 9.0),
            46.0,
            36.0,
            boxstyle="round,pad=1.5,rounding_size=4.0",
            facecolor=bg,
            edgecolor=fg,
            alpha=0.90,
            linewidth=0.6 * lw_base,
            zorder=6,
        )
    )
    ax.text(
        32.0,
        11.5,
        r"$\hat{\mathbf{n}}$",
        ha="center",
        va="top",
        color=fg,
        zorder=7,
    )
    cx, cy = 32.0, 31.5
    half_len = 15.5
    dx, dy = half_len * float(np.cos(theta_nem)), half_len * float(np.sin(theta_nem))
    for (tx, ty), col in (((dx, dy), DIR_POS_COLOR), ((-dx, -dy), DIR_NEG_COLOR)):
        ax.add_patch(
            FancyArrowPatch(
                (cx, cy),
                (cx + tx, cy + ty),
                arrowstyle="-|>",
                mutation_scale=10.5,
                facecolor=col,
                edgecolor=col,
                linewidth=1.25 * lw_base,
                shrinkA=0,
                shrinkB=0,
                zorder=7,
            )
        )


def _draw_cargo_velocity_arrows(
    ax,
    beads_xy_um: np.ndarray,
    beads_v_um_s: np.ndarray,
    scale_s: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    fg: str,
    bg: str,
    show_ref: bool = True,
    ref_v_um_s: float = 0.20,
    start_gap_um: float = 0.0,
) -> None:
    """Draw cargo velocity vectors with contrasting halo and optional reference scale arrow."""
    lw_base = float(mpl.rcParams.get("lines.linewidth", 1.5))
    halo = [pe.withStroke(linewidth=1.8 * lw_base, foreground=bg)]
    for (bx, by), (vx, vy) in zip(beads_xy_um, beads_v_um_s):
        if not (np.isfinite(vx) and np.isfinite(vy)):
            continue
        if not (xlim[0] <= bx <= xlim[1] and ylim[1] <= by <= ylim[0]):
            continue
        dx = float(vx) * float(scale_s)
        dy = float(vy) * float(scale_s)
        length = float(np.hypot(dx, dy))
        if length < 1e-3:
            continue
        ux, uy = dx / length, dy / length
        x0 = float(bx) + ux * float(start_gap_um)
        y0 = float(by) + uy * float(start_gap_um)
        arr = FancyArrowPatch(
            (x0, y0),
            (x0 + dx, y0 + dy),
            arrowstyle="-|>",
            mutation_scale=10.0,
            facecolor=fg,
            edgecolor=fg,
            shrinkA=0,
            shrinkB=0,
            zorder=8,
        )
        arr.set_path_effects(halo)
        ax.add_patch(arr)

    if show_ref:
        w = xlim[1] - xlim[0]
        h = ylim[0] - ylim[1]
        rx = xlim[0] + 0.055 * w
        ry = ylim[0] - 0.065 * h
        r_len = ref_v_um_s * float(scale_s)
        ref_arr = FancyArrowPatch(
            (rx, ry),
            (rx + r_len, ry),
            arrowstyle="-|>",
            mutation_scale=9.0,
            facecolor=fg,
            edgecolor=fg,
            shrinkA=0,
            shrinkB=0,
            zorder=8,
        )
        ref_arr.set_path_effects(halo)
        ax.add_patch(ref_arr)
        ax.text(
            rx + 0.5 * r_len,
            ry - 0.03 * h,
            rf"{ref_v_um_s:.1f} $\mu$m/s",
            ha="center",
            va="bottom",
            color=fg,
            bbox=dict(boxstyle="round,pad=0.12", facecolor=bg, edgecolor="none", alpha=0.8),
            zorder=8,
        )


def draw_polar_lanes(
    fig,
    dataset: str,
    view: str = "fov",
    vmax: float = 0.40,
    show_colorbar: bool = False,
    show_scalebar: bool = True,
    show_director: bool = True,
    show_zoom_box: bool = True,
    show_velocity_arrows: bool = True,
    show_cargo_circle: bool = True,
    axis_labels: bool = False,
):
    """Draw u_parallel(r) = u(r) . n_hat diverging map with magenta cargo overlay."""
    if view not in ("fov", "zoom"):
        raise ValueError(f"Unknown view: {view!r} (expected 'fov' or 'zoom')")

    ax = fig.add_subplot(111)
    npz_path = _resolve_npz(dataset)
    if npz_path is None:
        ax.text(
            0.5, 0.5,
            f"Missing:\npolar_lanes_{dataset}.npz\nRun analysis/plot_polar_lanes.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    dark = is_dark()
    fg = "#F8FAFC" if dark else "#111827"
    bg = "#0F172A" if dark else "white"

    data = np.load(npz_path)
    fov_w, fov_h = map(float, data["fov_um"])
    zx0, zx1, zy0, zy1 = map(float, data["zoom_bbox_um"])
    theta_nem = float(data["theta_nem_rad"])
    diam = float(data["diameter_um"])
    beads_xy = data["beads_xy_um"]
    beads_v = data["beads_v_um_s"] if "beads_v_um_s" in data.files else np.zeros((0, 2), dtype=np.float32)

    if view == "fov":
        u_par = data["u_par_fov"]
        cargo_alpha = data["cargo_alpha_fov"]
        extent = [0.0, fov_w, fov_h, 0.0]
        sb_len, sb_h, sb_x, sb_y = 50.0, 4.0, fov_w - 14.0, fov_h - 12.0
        vel_scale_s = 110.0
    else:
        u_par = data["u_par_zoom"]
        cargo_alpha = data["cargo_alpha_zoom"]
        extent = [zx0, zx1, zy1, zy0]
        sb_len, sb_h, sb_x, sb_y = 10.0, 1.0, zx1 - 3.5, zy1 - 3.0
        vel_scale_s = 55.0

    cmap = POLAR_LANE_CMAP.copy()
    cmap.set_bad(color="#1E293B" if dark else "#E5E7EB")

    im = ax.imshow(
        u_par, cmap=cmap, vmin=-float(vmax), vmax=float(vmax),
        extent=extent, origin="upper", interpolation="bilinear",
    )

    rgba = np.zeros((*cargo_alpha.shape, 4), dtype=np.float32)
    rgba[..., 0] = CARGO_MAGENTA_RGB[0]
    rgba[..., 1] = CARGO_MAGENTA_RGB[1]
    rgba[..., 2] = CARGO_MAGENTA_RGB[2]
    rgba[..., 3] = np.clip(cargo_alpha, 0.0, 1.0)
    ax.imshow(rgba, extent=extent, origin="upper", interpolation="nearest", zorder=3)

    if view == "fov":
        r_vis = max(0.5 * diam + 4.5, 2.2)
        for bx, by in beads_xy:
            if 0.0 <= bx <= fov_w and 0.0 <= by <= fov_h:
                ax.add_patch(
                    Circle((float(bx), float(by)), radius=r_vis, facecolor="none", edgecolor="#FF00D9", zorder=5)
                )
        if show_zoom_box:
            ax.add_patch(
                Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, facecolor="none", edgecolor=fg, linestyle="--", zorder=5)
            )
        if show_director:
            _draw_director_arrow(ax, theta_nem, fg, bg)
    elif show_cargo_circle:
        lw_thin = max(0.5, 0.45 * float(mpl.rcParams.get("lines.linewidth", 1.2)))
        for bx, by in beads_xy:
            if zx0 <= bx <= zx1 and zy0 <= by <= zy1:
                ax.add_patch(
                    Circle(
                        (float(bx), float(by)),
                        radius=0.5 * diam,
                        facecolor="none",
                        edgecolor="white",
                        linewidth=lw_thin,
                        alpha=0.95,
                        zorder=6,
                    )
                )

    if show_velocity_arrows and len(beads_v) > 0:
        if diam < 2.0:
            gap_um = (max(0.5 * diam + 4.5, 2.2) + 2.5) if view == "fov" else max(0.5 * diam + 1.8, 2.0)
        else:
            gap_um = 0.0
        _draw_cargo_velocity_arrows(
            ax,
            beads_xy,
            beads_v,
            vel_scale_s,
            (extent[0], extent[1]),
            (extent[2], extent[3]),
            fg,
            bg,
            show_ref=show_scalebar,
            start_gap_um=gap_um,
        )

    if show_scalebar:
        _draw_scalebar(ax, sb_x, sb_y, sb_len, sb_h, fg, bg)

    if show_colorbar:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(r"$u_\parallel = \mathbf{u}\cdot\hat{\mathbf{n}}\ [\mu\mathrm{m/s}]$")

    if axis_labels:
        ax.set_xlabel(r"$x\ [\mu\mathrm{m}]$")
        ax.set_ylabel(r"$y\ [\mu\mathrm{m}]$")
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def draw_polar_lanes_director(
    fig,
    dataset: str,
    show_signs: bool = True,
    show_angle: bool = False,
):
    """Draw standalone global nematic director n_hat double-arrow panel matched to dataset orientation."""
    ax = fig.add_subplot(111)
    npz_path = _resolve_npz(dataset)
    if npz_path is None:
        ax.text(
            0.5, 0.5,
            f"Missing:\npolar_lanes_{dataset}.npz\nRun analysis/plot_polar_lanes.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    dark = is_dark()
    fg = "#F8FAFC" if dark else "#111827"
    bg = "#0F172A" if dark else "white"

    data = np.load(npz_path)
    theta_nem = float(data["theta_nem_rad"])

    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(1.45, -1.45)
    ax.set_aspect("equal")
    ax.set_axis_off()

    half_len = 0.85
    dx = half_len * float(np.cos(theta_nem))
    dy = half_len * float(np.sin(theta_nem))
    lw_base = float(mpl.rcParams.get("lines.linewidth", 1.5))
    halo = [pe.withStroke(linewidth=2.0 * lw_base, foreground=bg)]

    for (tx, ty), col in (((dx, dy), DIR_POS_COLOR), ((-dx, -dy), DIR_NEG_COLOR)):
        arr = FancyArrowPatch(
            (0.0, 0.0),
            (tx, ty),
            arrowstyle="-|>",
            mutation_scale=12.0,
            facecolor=col,
            edgecolor=col,
            linewidth=lw_base * 1.25,
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
        arr.set_path_effects(halo)
        ax.add_patch(arr)

    if show_signs:
        for sign, lbl_txt, col in ((1.0, r"$+\hat{\mathbf{n}}$", DIR_POS_COLOR), (-1.0, r"$-\hat{\mathbf{n}}$", DIR_NEG_COLOR)):
            ax.text(
                sign * 1.24 * dx,
                sign * 1.24 * dy,
                lbl_txt,
                ha="center",
                va="center",
                color=col,
                path_effects=[pe.withStroke(linewidth=2.2, foreground=bg)],
                zorder=5,
            )
    else:
        ax.text(
            0.0,
            -0.32,
            r"$\hat{\mathbf{n}}$",
            ha="center",
            va="bottom",
            color=fg,
            path_effects=[pe.withStroke(linewidth=2.2, foreground=bg)],
            zorder=5,
        )

    if show_angle:
        ax.text(
            0.0,
            1.30,
            rf"$\theta_{{\mathrm{{nem}}}} = {np.rad2deg(theta_nem):+.1f}^\circ$",
            ha="center",
            va="bottom",
            color=fg,
            zorder=5,
        )


def draw_polar_lanes_colorbar(
    fig,
    vmax: float = 0.40,
    orientation: str = "vertical",
    label: str = r"$u_\parallel = \mathbf{u}\cdot\hat{\mathbf{n}}\ [\mu\mathrm{m/s}]$",
):
    """Draw standalone diverging BrBG colorbar for polar lane maps."""
    if orientation not in ("vertical", "horizontal"):
        raise ValueError(f"Unknown orientation: {orientation!r} (expected 'vertical' or 'horizontal')")

    ax = fig.add_subplot(111)
    ax.set_box_aspect(12.0 if orientation == "vertical" else 1.0 / 12.0)

    v = float(vmax)
    sm = ScalarMappable(norm=Normalize(vmin=-v, vmax=v), cmap=POLAR_LANE_CMAP)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax, orientation=orientation)
    cbar.set_ticks([-v, -0.5 * v, 0.0, 0.5 * v, v])
    if label:
        cbar.set_label(label)
