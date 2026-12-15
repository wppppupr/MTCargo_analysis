#!/usr/bin/env python3
"""
Visualize polar lanes via velocity projection u_parallel(r) = u(r) . n_hat
onto the global nematic director n_hat, with cargo beads overlaid in magenta,
for beads06um001 (2R_c = 0.63 um) and beads5um003 (2R_c = 5.0 um).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter
import zarr

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent

NAS_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads"),
]
LOCAL_OUT_DIR = REPO_ROOT / "figure" / "polar_lanes"

SCALE_UM_PER_PX = 0.11
FRAME_INTERVAL_S = 4.0
VEL_TO_UM_S = SCALE_UM_PER_PX / FRAME_INTERVAL_S  # 0.0275 (um/s per px/frame)
FOV_STRIDE = 4
ZOOM_SIZE_UM = 60.0
DEFAULT_VMAX_UM_S = 0.40

DATASETS = {
    "beads06um001": {
        "rel_dir": Path("beads06um/20260716/beads06um001"),
        "diameter_um": 0.63,
        "label": r"$2R_c = 0.63\ \mu\mathrm{m}$ (beads06um001)",
        "short_label": r"$2R_c = 0.63\ \mu\mathrm{m}$",
        "default_frame": 200,
    },
    "beads5um003": {
        "rel_dir": Path("beads5um/20260715/beads5um003"),
        "diameter_um": 5.00,
        "label": r"$2R_c = 5.0\ \mu\mathrm{m}$ (beads5um003)",
        "short_label": r"$2R_c = 5.0\ \mu\mathrm{m}$",
        "default_frame": 100,
    },
}

_BRBG_RAW = matplotlib.colormaps["BrBG"]
POLAR_LANE_CMAP = ListedColormap(_BRBG_RAW(np.linspace(0.10, 0.90, 256)), name="BrBG_trimmed")
DIR_POS_COLOR = matplotlib.colors.to_hex(_BRBG_RAW(0.88))
DIR_NEG_COLOR = matplotlib.colors.to_hex(_BRBG_RAW(0.12))
CARGO_MAGENTA_RGB = (1.0, 0.0, 0.85)


def _find_nas_root() -> Path | None:
    return next((p for p in NAS_CANDIDATES if p.exists()), None)


def _block_mean_4x4(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape
    h4, w4 = (h // FOV_STRIDE) * FOV_STRIDE, (w // FOV_STRIDE) * FOV_STRIDE
    return (
        arr[:h4, :w4]
        .reshape(h4 // FOV_STRIDE, FOV_STRIDE, w4 // FOV_STRIDE, FOV_STRIDE)
        .mean(axis=(1, 3))
        .astype(np.float32)
    )


def _block_max_4x4(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape
    h4, w4 = (h // FOV_STRIDE) * FOV_STRIDE, (w // FOV_STRIDE) * FOV_STRIDE
    return (
        arr[:h4, :w4]
        .reshape(h4 // FOV_STRIDE, FOV_STRIDE, w4 // FOV_STRIDE, FOV_STRIDE)
        .max(axis=(1, 3))
        .astype(np.float32)
    )


def _build_cargo_alpha(beads_img: np.ndarray, diameter_um: float) -> np.ndarray:
    """Build clean [0, 1] fluorescence alpha map suppressing integer camera noise."""
    raw = beads_img.astype(np.float32)
    if diameter_um < 1.5:
        # Small 0.63 um cargo: sharp bright point-like peak on flat background
        med = float(np.median(raw))
        mad = float(np.median(np.abs(raw - med)))
        sigma_est = max(1.4826 * mad, 1.0)
        thr = med + max(8.0, 6.0 * sigma_est)
        high = max(float(np.percentile(raw, 99.995)), thr + 12.0)
        alpha = np.clip((raw - thr) / max(high - thr, 1.0), 0.0, 1.0)
        return np.power(alpha, 0.75).astype(np.float32)

    # Large 5 um cargo: gently smooth 1-count integer background noise, keep bead disk solid
    smooth = gaussian_filter(raw, sigma=2.5)
    bg = float(np.median(smooth))
    above = smooth - bg
    bg_hi = float(np.percentile(above, 99.5))
    thr = max(bg_hi + 0.30, 0.42)
    peak = max(float(np.percentile(above, 99.92)), thr + 1.0)
    alpha = np.clip((above - thr) / max(peak - thr, 0.5), 0.0, 1.0)
    return np.power(alpha, 0.55).astype(np.float32)


def _compute_global_nematic_and_orders(u: np.ndarray, v: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Compute global nematic director angle (cos >= 0), S_global, Phi_global, and valid mask."""
    mag = np.hypot(u, v)
    valid = np.isfinite(u) & np.isfinite(v) & (mag > 1e-6) & (mag < 30.0)
    if not np.any(valid):
        raise RuntimeError("No valid optical flow pixels found.")
    uh = u[valid] / mag[valid]
    vh = v[valid] / mag[valid]
    q_xx = float(np.mean(uh * uh - vh * vh))
    q_xy = float(np.mean(2.0 * uh * vh))
    s_global = float(np.hypot(q_xx, q_xy))
    phi_global = float(np.hypot(np.mean(uh), np.mean(vh)))
    theta_nem = 0.5 * float(np.arctan2(q_xy, q_xx))
    # Fix sign ambiguity so cos(theta_nem) >= 0 (points rightward)
    if np.cos(theta_nem) < 0:
        theta_nem = (theta_nem + np.pi) % (2.0 * np.pi)
        if theta_nem > np.pi:
            theta_nem -= 2.0 * np.pi
    return theta_nem, s_global, phi_global, valid


def _choose_zoom_bbox_um(
    beads_xy_um: np.ndarray,
    fov_w_um: float,
    fov_h_um: float,
    zoom_size_um: float = ZOOM_SIZE_UM,
) -> np.ndarray:
    """Choose a [x0, x1, y0, y1] (um) square box framing tracked bead(s)."""
    if len(beads_xy_um) == 0:
        cx, cy = 0.5 * fov_w_um, 0.5 * fov_h_um
    elif len(beads_xy_um) == 1:
        cx, cy = float(beads_xy_um[0, 0]), float(beads_xy_um[0, 1])
    else:
        # Midpoint of tracked beads in frame; if span exceeds zoom box, center on the first bead
        span = np.ptp(beads_xy_um, axis=0)
        if np.max(span) <= 0.78 * zoom_size_um:
            cx, cy = float(np.mean(beads_xy_um[:, 0])), float(np.mean(beads_xy_um[:, 1]))
        else:
            cx, cy = float(beads_xy_um[0, 0]), float(beads_xy_um[0, 1])

    half = 0.5 * zoom_size_um
    x0 = float(np.clip(cx - half, 0.0, fov_w_um - zoom_size_um))
    y0 = float(np.clip(cy - half, 0.0, fov_h_um - zoom_size_um))
    return np.array([x0, x0 + zoom_size_um, y0, y0 + zoom_size_um], dtype=np.float32)


def _compute_bead_velocities_um_s(tr: pd.DataFrame, sub_tr: pd.DataFrame, frm: int) -> np.ndarray:
    """Compute instantaneous forward cargo velocity (vx, vy) [um/s] matching GFP_flows[frm]."""
    if sub_tr.empty:
        return np.zeros((0, 2), dtype=np.float32)

    vels = np.full((len(sub_tr), 2), np.nan, dtype=np.float32)
    for idx, (_, row) in enumerate(sub_tr.iterrows()):
        pid = row["particle"]
        g = tr[tr["particle"] == pid].sort_values("frame")
        if len(g) < 2:
            continue
        frames = g["frame"].to_numpy(dtype=np.int64)
        xs = g["x"].to_numpy(dtype=np.float64)
        ys = g["y"].to_numpy(dtype=np.float64)
        pos_arr = np.where(frames == frm)[0]
        if len(pos_arr) == 0:
            continue
        i0 = int(pos_arr[0])
        if i0 + 1 < len(frames):
            df = int(frames[i0 + 1] - frames[i0])
            vx = (xs[i0 + 1] - xs[i0]) * VEL_TO_UM_S / df
            vy = (ys[i0 + 1] - ys[i0]) * VEL_TO_UM_S / df
        elif i0 > 0:
            df = int(frames[i0] - frames[i0 - 1])
            vx = (xs[i0] - xs[i0 - 1]) * VEL_TO_UM_S / df
            vy = (ys[i0] - ys[i0 - 1]) * VEL_TO_UM_S / df
        else:
            continue
        vels[idx, 0] = float(vx)
        vels[idx, 1] = float(vy)
    return vels


def process_dataset(nas_root: Path, name: str, frame_override: int | None = None) -> dict:
    """Load frame data, compute u_parallel and cargo overlay, and save .npz cache."""
    cfg = DATASETS[name]
    ed = nas_root / cfg["rel_dir"]
    if not ed.exists():
        raise FileNotFoundError(f"Experiment directory not found: {ed}")

    frm = int(cfg["default_frame"] if frame_override is None else frame_override)
    diam_um = float(cfg["diameter_um"])

    with h5py.File(ed / "GFP_flows.h5", "r") as f:
        ds = f["flows"]
        n_frames, n_ch, H, W = ds.shape
        if not (0 <= frm < n_frames):
            raise IndexError(f"{name}: frame {frm} out of bounds [0, {n_frames})")
        u_px = ds[frm, 0, :, :].astype(np.float32)
        v_px = ds[frm, 1, :, :].astype(np.float32)

    bz = zarr.open(str(ed / "beads.zarr"), mode="r")
    beads_img = np.asarray(bz[frm])

    tr = pd.read_csv(ed / "beads_tracks.csv")
    sub_tr = tr[tr["frame"] == frm].sort_values("particle")
    beads_xy_um = (
        np.column_stack([
            sub_tr["x"].to_numpy(dtype=np.float32) * SCALE_UM_PER_PX,
            sub_tr["y"].to_numpy(dtype=np.float32) * SCALE_UM_PER_PX,
        ])
        if not sub_tr.empty
        else np.zeros((0, 2), dtype=np.float32)
    )
    beads_v_um_s = _compute_bead_velocities_um_s(tr, sub_tr, frm)

    theta_nem, s_global, phi_global, valid = _compute_global_nematic_and_orders(u_px, v_px)
    nx, ny = float(np.cos(theta_nem)), float(np.sin(theta_nem))
    u_par_full = (u_px * nx + v_px * ny) * np.float32(VEL_TO_UM_S)
    u_par_full = np.where(valid, u_par_full, np.nan).astype(np.float32)

    cargo_alpha_full = _build_cargo_alpha(beads_img, diameter_um=diam_um)

    # Full-FOV downsampled arrays
    u_par_fov = _block_mean_4x4(u_par_full)
    cargo_alpha_fov = _block_max_4x4(cargo_alpha_full)
    if diam_um < 1.5:
        # Ensure sub-pixel 0.63 um cargo remains clearly visible in 281.6 um full FOV
        cargo_alpha_fov = maximum_filter(cargo_alpha_fov, size=3).astype(np.float32)

    fov_w_um = float(W * SCALE_UM_PER_PX)
    fov_h_um = float(H * SCALE_UM_PER_PX)
    zoom_bbox_um = _choose_zoom_bbox_um(beads_xy_um, fov_w_um, fov_h_um)

    zx0 = int(round(zoom_bbox_um[0] / SCALE_UM_PER_PX))
    zx1 = int(round(zoom_bbox_um[1] / SCALE_UM_PER_PX))
    zy0 = int(round(zoom_bbox_um[2] / SCALE_UM_PER_PX))
    zy1 = int(round(zoom_bbox_um[3] / SCALE_UM_PER_PX))

    u_par_zoom = u_par_full[zy0:zy1, zx0:zx1].copy()
    cargo_alpha_zoom = cargo_alpha_full[zy0:zy1, zx0:zx1].copy()
    if diam_um < 1.5:
        cargo_alpha_zoom = maximum_filter(cargo_alpha_zoom, size=2).astype(np.float32)

    payload = {
        "dataset": np.array(name),
        "diameter_um": np.array(diam_um, dtype=np.float32),
        "frame": np.array(frm, dtype=np.int32),
        "theta_nem_rad": np.array(theta_nem, dtype=np.float32),
        "S_global": np.array(s_global, dtype=np.float32),
        "Phi_global": np.array(phi_global, dtype=np.float32),
        "fov_um": np.array([fov_w_um, fov_h_um], dtype=np.float32),
        "zoom_bbox_um": np.array(
            [zx0 * SCALE_UM_PER_PX, zx1 * SCALE_UM_PER_PX, zy0 * SCALE_UM_PER_PX, zy1 * SCALE_UM_PER_PX],
            dtype=np.float32,
        ),
        "beads_xy_um": beads_xy_um.astype(np.float32),
        "beads_v_um_s": beads_v_um_s.astype(np.float32),
        "u_par_fov": u_par_fov,
        "cargo_alpha_fov": cargo_alpha_fov,
        "u_par_zoom": u_par_zoom,
        "cargo_alpha_zoom": cargo_alpha_zoom,
    }

    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    local_npz = LOCAL_OUT_DIR / f"polar_lanes_{name}.npz"
    np.savez_compressed(local_npz, **payload)
    nas_out_dir = nas_root / "figure" / "polar_lanes"
    if (nas_root / "figure").exists():
        nas_out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(nas_out_dir / f"polar_lanes_{name}.npz", **payload)

    v_desc = [f"{float(np.hypot(vx, vy)):.3f}" for vx, vy in beads_v_um_s]
    print(
        f"[{name}] frm={frm}, theta_nem={np.rad2deg(theta_nem):+.1f} deg, "
        f"S={s_global:.3f}, Phi={phi_global:.3f}, "
        f"u_par p95={np.nanpercentile(np.abs(u_par_fov), 95):.3f} um/s, "
        f"beads_fov_nz={int(np.count_nonzero(cargo_alpha_fov > 0.1))}, "
        f"|v_cargo|={v_desc} um/s, saved={local_npz.name}"
    )
    return payload


def _overlay_magenta(ax, alpha_map: np.ndarray, extent: list[float]) -> None:
    rgba = np.zeros((*alpha_map.shape, 4), dtype=np.float32)
    rgba[..., 0] = CARGO_MAGENTA_RGB[0]
    rgba[..., 1] = CARGO_MAGENTA_RGB[1]
    rgba[..., 2] = CARGO_MAGENTA_RGB[2]
    rgba[..., 3] = np.clip(alpha_map, 0.0, 1.0)
    ax.imshow(rgba, extent=extent, origin="upper", interpolation="nearest", zorder=3)


def _draw_scalebar(ax, x_right_um: float, y_bottom_um: float, length_um: float, bar_h_um: float) -> None:
    x0 = x_right_um - length_um
    rect = Rectangle((x0, y_bottom_um - bar_h_um), length_um, bar_h_um, facecolor="#111827", edgecolor="white", lw=0.8, zorder=6)
    ax.add_patch(rect)
    ax.text(
        x0 + 0.5 * length_um,
        y_bottom_um - 1.6 * bar_h_um,
        rf"{length_um:.0f} $\mu$m",
        ha="center",
        va="bottom",
        color="#111827",
        fontsize=8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
        zorder=7,
    )


def _draw_director_arrow(ax, fov_w_um: float, fov_h_um: float, theta_nem: float) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (9.0, 9.0),
            46.0,
            36.0,
            boxstyle="round,pad=1.5,rounding_size=4.0",
            facecolor="white",
            edgecolor="#111827",
            alpha=0.90,
            linewidth=0.8,
            zorder=6,
        )
    )
    ax.text(
        32.0,
        11.5,
        r"$\hat{\mathbf{n}}$",
        ha="center",
        va="top",
        color="#111827",
        fontsize=9,
        fontweight="bold",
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
                linewidth=2.0,
                shrinkA=0,
                shrinkB=0,
                zorder=7,
            )
        )


def _draw_bead_circles(
    ax,
    beads_xy_um: np.ndarray,
    radius_um: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    pad_um: float = 1.5,
    edgecolor: str = "#FF00D9",
    linewidth: float = 1.2,
    alpha: float = 0.95,
    zorder: int = 5,
) -> None:
    r_vis = max(radius_um + pad_um, 0.0 if pad_um == 0.0 else 2.2)
    for bx, by in beads_xy_um:
        if xlim[0] <= bx <= xlim[1] and ylim[1] <= by <= ylim[0]:
            circ = Circle(
                (float(bx), float(by)),
                radius=r_vis,
                facecolor="none",
                edgecolor=edgecolor,
                linestyle="-",
                linewidth=linewidth,
                alpha=alpha,
                zorder=zorder,
            )
            ax.add_patch(circ)


def _draw_cargo_velocity_arrows(
    ax,
    beads_xy_um: np.ndarray,
    beads_v_um_s: np.ndarray,
    scale_s: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    ref_v_um_s: float = 0.20,
    show_ref: bool = True,
    start_gap_um: float = 0.0,
) -> None:
    """Draw cargo velocity vectors v_cargo with a white halo and quantitative scale arrow."""
    halo = [pe.withStroke(linewidth=3.0, foreground="white")]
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
            mutation_scale=11.0,
            facecolor="#111827",
            edgecolor="#111827",
            linewidth=1.8,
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
            mutation_scale=10.0,
            facecolor="#111827",
            edgecolor="#111827",
            linewidth=1.8,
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
            color="#111827",
            fontsize=7.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=8,
        )


def render_standalone_figures(data_map: dict[str, dict], nas_root: Path | None, vmax: float) -> None:
    cmap = POLAR_LANE_CMAP.copy()
    cmap.set_bad(color="#E5E7EB")

    # Individual 2-panel figures (FOV + 60 um zoom)
    for name, d in data_map.items():
        fov_w, fov_h = map(float, d["fov_um"])
        zx0, zx1, zy0, zy1 = map(float, d["zoom_bbox_um"])
        th = float(d["theta_nem_rad"])
        diam = float(d["diameter_um"])
        beads_xy = d["beads_xy_um"]

        fig, (ax_fov, ax_z) = plt.subplots(
            1, 2, figsize=(9.2, 4.1), gridspec_kw={"width_ratios": [fov_w / fov_h, 1.0]}, constrained_layout=True
        )
        im = ax_fov.imshow(
            d["u_par_fov"], cmap=cmap, vmin=-vmax, vmax=vmax,
            extent=[0.0, fov_w, fov_h, 0.0], origin="upper", interpolation="bilinear",
        )
        _overlay_magenta(ax_fov, d["cargo_alpha_fov"], [0.0, fov_w, fov_h, 0.0])
        _draw_bead_circles(ax_fov, beads_xy, 0.5 * diam, (0.0, fov_w), (fov_h, 0.0), pad_um=4.5)
        ax_fov.add_patch(
            Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, facecolor="none", edgecolor="#111827", linestyle="--", lw=1.2, zorder=5)
        )
        _draw_cargo_velocity_arrows(
            ax_fov, beads_xy, d["beads_v_um_s"], 110.0, (0.0, fov_w), (fov_h, 0.0),
            start_gap_um=(max(0.5 * diam + 4.5, 2.2) + 2.5) if diam < 2.0 else 0.0,
        )
        _draw_director_arrow(ax_fov, fov_w, fov_h, th)
        _draw_scalebar(ax_fov, fov_w - 14.0, fov_h - 12.0, 50.0, 4.0)
        ax_fov.set_title(
            f"{DATASETS[name]['label']}  (frame {int(d['frame'])}, $S={float(d['S_global']):.2f}$, $\\Phi={float(d['Phi_global']):.2f}$)",
            fontsize=9.5,
        )
        ax_fov.set_xticks([])
        ax_fov.set_yticks([])

        ax_z.imshow(
            d["u_par_zoom"], cmap=cmap, vmin=-vmax, vmax=vmax,
            extent=[zx0, zx1, zy1, zy0], origin="upper", interpolation="bilinear",
        )
        _overlay_magenta(ax_z, d["cargo_alpha_zoom"], [zx0, zx1, zy1, zy0])
        _draw_bead_circles(ax_z, beads_xy, 0.5 * diam, (zx0, zx1), (zy1, zy0), pad_um=0.0, edgecolor="white", linewidth=0.65, zorder=6)
        _draw_cargo_velocity_arrows(
            ax_z, beads_xy, d["beads_v_um_s"], 55.0, (zx0, zx1), (zy1, zy0),
            start_gap_um=max(0.5 * diam + 1.8, 2.0) if diam < 2.0 else 0.0,
        )
        _draw_scalebar(ax_z, zx1 - 3.5, zy1 - 3.0, 10.0, 1.0)
        ax_z.set_title(rf"Zoomed view ($60 \times 60\ \mu\mathrm{{m}}$)", fontsize=9.5)
        ax_z.set_xticks([])
        ax_z.set_yticks([])

        cbar = fig.colorbar(im, ax=[ax_fov, ax_z], shrink=0.86, pad=0.02)
        cbar.set_label(r"$u_\parallel(\mathbf{r}) = \mathbf{u}(\mathbf{r}) \cdot \hat{\mathbf{n}}\ [\mu\mathrm{m/s}]$", fontsize=9)

        for ext in ("png", "pdf"):
            fig.savefig(LOCAL_OUT_DIR / f"polar_lanes_{name}.{ext}", dpi=300)
            if nas_root is not None and (nas_root / "figure").exists():
                fig.savefig(nas_root / "figure" / "polar_lanes" / f"polar_lanes_{name}.{ext}", dpi=300)
        plt.close(fig)

    # Side-by-side 2x2 comparison figure (top: full FOV, bottom: 60x60 um zoom)
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 8.2), constrained_layout=True)
    order = ["beads06um001", "beads5um003"]
    last_im = None
    for col, name in enumerate(order):
        d = data_map[name]
        fov_w, fov_h = map(float, d["fov_um"])
        zx0, zx1, zy0, zy1 = map(float, d["zoom_bbox_um"])
        th = float(d["theta_nem_rad"])
        diam = float(d["diameter_um"])
        beads_xy = d["beads_xy_um"]

        ax_top = axes[0, col]
        last_im = ax_top.imshow(
            d["u_par_fov"], cmap=cmap, vmin=-vmax, vmax=vmax,
            extent=[0.0, fov_w, fov_h, 0.0], origin="upper", interpolation="bilinear",
        )
        _overlay_magenta(ax_top, d["cargo_alpha_fov"], [0.0, fov_w, fov_h, 0.0])
        _draw_bead_circles(ax_top, beads_xy, 0.5 * diam, (0.0, fov_w), (fov_h, 0.0), pad_um=4.5)
        ax_top.add_patch(
            Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, facecolor="none", edgecolor="#111827", linestyle="--", lw=1.2, zorder=5)
        )
        _draw_cargo_velocity_arrows(
            ax_top, beads_xy, d["beads_v_um_s"], 110.0, (0.0, fov_w), (fov_h, 0.0),
            start_gap_um=(max(0.5 * diam + 4.5, 2.2) + 2.5) if diam < 2.0 else 0.0,
        )
        _draw_director_arrow(ax_top, fov_w, fov_h, th)
        _draw_scalebar(ax_top, fov_w - 14.0, fov_h - 12.0, 50.0, 4.0)
        ax_top.set_title(
            f"{DATASETS[name]['label']}\nframe {int(d['frame'])}, $S={float(d['S_global']):.2f}$, $\\Phi={float(d['Phi_global']):.2f}$",
            fontsize=9.5,
        )
        ax_top.set_xticks([])
        ax_top.set_yticks([])

        ax_bot = axes[1, col]
        ax_bot.imshow(
            d["u_par_zoom"], cmap=cmap, vmin=-vmax, vmax=vmax,
            extent=[zx0, zx1, zy1, zy0], origin="upper", interpolation="bilinear",
        )
        _overlay_magenta(ax_bot, d["cargo_alpha_zoom"], [zx0, zx1, zy1, zy0])
        _draw_bead_circles(ax_bot, beads_xy, 0.5 * diam, (zx0, zx1), (zy1, zy0), pad_um=0.0, edgecolor="white", linewidth=0.65, zorder=6)
        _draw_cargo_velocity_arrows(
            ax_bot, beads_xy, d["beads_v_um_s"], 55.0, (zx0, zx1), (zy1, zy0),
            start_gap_um=max(0.5 * diam + 1.8, 2.0) if diam < 2.0 else 0.0,
        )
        _draw_scalebar(ax_bot, zx1 - 3.5, zy1 - 3.0, 10.0, 1.0)
        ax_bot.set_title(rf"Zoomed view ($60 \times 60\ \mu\mathrm{{m}}$): {DATASETS[name]['short_label']}", fontsize=9.5)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])

    cbar = fig.colorbar(last_im, ax=axes.ravel().tolist(), shrink=0.55, pad=0.02)
    cbar.set_label(r"$u_\parallel(\mathbf{r}) = \mathbf{u}(\mathbf{r}) \cdot \hat{\mathbf{n}}\ [\mu\mathrm{m/s}]$", fontsize=10)

    for ext in ("png", "pdf"):
        out_p = LOCAL_OUT_DIR / f"polar_lanes_beads06um001_vs_beads5um003.{ext}"
        fig.savefig(out_p, dpi=300)
        if nas_root is not None and (nas_root / "figure").exists():
            fig.savefig(nas_root / "figure" / "polar_lanes" / out_p.name, dpi=300)
    plt.close(fig)
    print(f"Saved combined figure to {LOCAL_OUT_DIR / 'polar_lanes_beads06um001_vs_beads5um003.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize polar lanes u_parallel with magenta cargo overlay.")
    parser.add_argument("--frame-06", type=int, default=None, help="Frame index for beads06um001 (default: 200)")
    parser.add_argument("--frame-5", type=int, default=None, help="Frame index for beads5um003 (default: 100)")
    parser.add_argument("--vmax", type=float, default=DEFAULT_VMAX_UM_S, help="Symmetric colorbar limit in um/s (default: 0.40)")
    args = parser.parse_args()

    nas_root = _find_nas_root()
    if nas_root is None:
        raise FileNotFoundError("NAS dataset root not mounted (/Volumes/data/Sasaki/MTsingleBeads).")

    data_map = {
        "beads06um001": process_dataset(nas_root, "beads06um001", args.frame_06),
        "beads5um003": process_dataset(nas_root, "beads5um003", args.frame_5),
    }
    render_standalone_figures(data_map, nas_root=nas_root, vmax=float(args.vmax))


if __name__ == "__main__":
    main()
