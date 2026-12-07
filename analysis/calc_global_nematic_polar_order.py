#!/usr/bin/env python3
"""
Compute matched FOV-global nematic order S_global and polar order Phi_global
from the exact same optical flow field, valid pixel mask, FOV, and cleansed
experiment/frame ranges.

Definitions per frame t (over valid pixels where |(u, v)| > 1e-6):
  u_hat = u / |v|, v_hat = v / |v|
  Phi_global(t) = sqrt(<u_hat>^2 + <v_hat>^2)             = |<exp(i * theta)>|
  S_global(t)   = sqrt(<u_hat^2 - v_hat^2>^2 + <2*u_hat*v_hat>^2) = |<exp(2i * theta)>|
Also computes whole-FOV structural nematic order from fluorescence AFT
orientations (MTs_im_theta.zarr, matching cutoff and ::5 frame stride)
for Supplementary Material comparison:
  S_AFT,FOV(t) = |<exp(2i * theta_AFT)>_FOV|
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple

import h5py
import numpy as np
import pandas as pd
import zarr

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
for p in (str(REPO_ROOT), str(CURRENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from libs.experiment_cutoff import get_cutoff_frame  # noqa: E402
import verify_cos_decomposition as vcd  # noqa: E402

NAS_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads"),
]
ROOT_DIR = next((p for p in NAS_CANDIDATES if p.exists()), REPO_ROOT)
OUT_DIR = (
    ROOT_DIR / "figure" / "global_order"
    if any(p.exists() for p in NAS_CANDIDATES)
    else REPO_ROOT / "figure" / "global_order"
)


def _frame_orders(u: np.ndarray, v: np.ndarray) -> Tuple[float, float] | None:
    """Compute matched (S_global, Phi_global) on valid pixels (|flow| > 1e-6) of one frame."""
    mag = np.hypot(u, v)
    mask = mag > 1e-6
    if not np.any(mask):
        return None
    uh = u[mask] / mag[mask]
    vh = v[mask] / mag[mask]
    p_t = float(np.hypot(np.mean(uh), np.mean(vh)))
    s_t = float(np.hypot(np.mean(uh * uh - vh * vh), np.mean(2.0 * uh * vh)))
    return s_t, p_t


def _orders_from_cache(h5_path: Path, stride_xy: int, cut: int | None, source_tag: str) -> Tuple[float, float, float, float, int, str] | None:
    """Compute time-averaged (S, P) and frame SDs from an f5 optical-flow cache."""
    if not h5_path.exists():
        return None
    with h5py.File(h5_path, "r") as f:
        if "mx" not in f or "my" not in f:
            return None
        u = f["mx"][:, ::stride_xy, ::stride_xy].astype(np.float32)
        v = f["my"][:, ::stride_xy, ::stride_xy].astype(np.float32)
    if cut is not None:
        max_idx = (cut // 5) + 1
        u, v = u[:max_idx], v[:max_idx]
    s_vals, p_vals = [], []
    for t in range(u.shape[0]):
        res = _frame_orders(u[t], v[t])
        if res is not None:
            s_vals.append(res[0])
            p_vals.append(res[1])
    if not s_vals:
        return None
    s_arr = np.asarray(s_vals, dtype=float)
    p_arr = np.asarray(p_vals, dtype=float)
    return (
        float(np.mean(s_arr)),
        float(np.mean(p_arr)),
        float(np.std(s_arr, ddof=1)) if len(s_arr) > 1 else 0.0,
        float(np.std(p_arr, ddof=1)) if len(p_arr) > 1 else 0.0,
        int(len(s_arr)),
        source_tag,
    )


def compute_matched_global_orders(ed: Path, pixel_stride: int = 8, frame_stride: int = 5) -> Tuple[float, float, float, float, int, str]:
    """Compute matched FOV-global nematic and polar orders from the same flow field."""
    cut = get_cutoff_frame(ed.name)

    for fname, stride_xy, tag in (
        ("mt_flow_cache_s8_f5.h5", 1, "cache_s8_f5"),
        ("mt_flow_cache_s4_f5.h5", 2, "cache_s4_f5"),
    ):
        res = _orders_from_cache(ed / fname, stride_xy=stride_xy, cut=cut, source_tag=tag)
        if res is not None:
            return res

    flow_p = ed / "GFP_flows.h5"
    if not flow_p.exists():
        raise FileNotFoundError(f"No optical flow cache or GFP_flows.h5 found in {ed}")

    s_vals, p_vals = [], []
    with h5py.File(flow_p, "r") as f:
        key = "flows" if "flows" in f else list(f.keys())[0]
        ds = f[key]
        shape = ds.shape
        channel_first = shape[1] == 2
        n_frames = min(shape[0], cut + 1) if cut is not None else shape[0]
        for t in range(0, n_frames, frame_stride):
            if channel_first:
                u = ds[t, 0, ::pixel_stride, ::pixel_stride].astype(np.float32)
                v = ds[t, 1, ::pixel_stride, ::pixel_stride].astype(np.float32)
            else:
                u = ds[t, ::pixel_stride, ::pixel_stride, 0].astype(np.float32)
                v = ds[t, ::pixel_stride, ::pixel_stride, 1].astype(np.float32)
            res = _frame_orders(u, v)
            if res is not None:
                s_vals.append(res[0])
                p_vals.append(res[1])

    if not s_vals:
        raise RuntimeError(f"All frames empty in {flow_p}")
    s_arr = np.asarray(s_vals, dtype=float)
    p_arr = np.asarray(p_vals, dtype=float)
    return (
        float(np.mean(s_arr)),
        float(np.mean(p_arr)),
        float(np.std(s_arr, ddof=1)) if len(s_arr) > 1 else 0.0,
        float(np.std(p_arr, ddof=1)) if len(p_arr) > 1 else 0.0,
        int(len(s_arr)),
        f"raw_flow(s{pixel_stride}_f{frame_stride})",
    )


def compute_aft_fov_nematic_order(ed: Path, frame_stride: int = 5) -> Tuple[float, float, int]:
    """Compute whole-FOV structural nematic order S_AFT,FOV from MTs_im_theta.zarr."""
    theta_path = ed / "MTs_im_theta.zarr"
    if not theta_path.exists():
        raise FileNotFoundError(f"MTs_im_theta.zarr not found in {ed}")
    z = zarr.open(str(theta_path), mode="r")
    cut = get_cutoff_frame(ed.name)
    n_frames = min(z.shape[0], cut + 1) if cut is not None else z.shape[0]
    s_vals = []
    for t in range(0, n_frames, frame_stride):
        ft = z[t]
        m = np.isfinite(ft)
        if np.any(m):
            ft_v = ft[m]
            s_vals.append(float(np.hypot(np.mean(np.cos(2.0 * ft_v)), np.mean(np.sin(2.0 * ft_v)))))
    if not s_vals:
        raise RuntimeError(f"No valid AFT angles in {theta_path}")
    s_arr = np.asarray(s_vals, dtype=float)
    return (
        float(np.mean(s_arr)),
        float(np.std(s_arr, ddof=1)) if len(s_arr) > 1 else 0.0,
        int(len(s_arr)),
    )


def _process_experiment(task: tuple[dict, Path]) -> dict:
    """Compute both flow-based and AFT-based FOV orders for a single experiment."""
    b_info, ed = task
    s_mean, p_mean, s_std_t, p_std_t, n_frm, src = compute_matched_global_orders(ed)
    s_aft_mean, s_aft_std_t, n_frm_aft = compute_aft_fov_nematic_order(ed)
    return {
        "bead_name": b_info["name"],
        "exp_path": str(ed),
        "exp_name": ed.name,
        "diameter_um": float(b_info["diameter_um"]),
        "radius_um": float(b_info["radius_um"]),
        "marker": b_info["marker"],
        "nematic_order": s_mean,
        "polar_order": p_mean,
        "polar_source": src,
        "n_frames_used": n_frm,
        "nematic_order_std_t": s_std_t,
        "polar_order_std_t": p_std_t,
        "nematic_order_aft_fov": s_aft_mean,
        "nematic_order_aft_fov_std_t": s_aft_std_t,
        "n_frames_aft": n_frm_aft,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[dict, Path]] = []
    for b_info in vcd.BEADS_INFO:
        for ed in vcd.find_experiment_dirs(ROOT_DIR, b_info["name"]):
            tasks.append((b_info, ed))

    with ThreadPoolExecutor(max_workers=6) as pool:
        exp_rows = list(pool.map(_process_experiment, tasks))

    df_exp = pd.DataFrame(exp_rows)
    sum_rows = []
    for b_info in vcd.BEADS_INFO:
        bname = b_info["name"]
        df_b = df_exp[df_exp["bead_name"] == bname]
        n_exp = len(df_b)
        sum_rows.append({
            "bead_name": bname,
            "diameter_um": float(b_info["diameter_um"]),
            "radius_um": float(b_info["radius_um"]),
            "marker": b_info["marker"],
            "label": b_info["label"],
            "n_nem": n_exp,
            "nematic_mean": float(df_b["nematic_order"].mean()),
            "nematic_std": float(df_b["nematic_order"].std(ddof=1)) if n_exp > 1 else 0.0,
            "n_pol": n_exp,
            "polar_mean": float(df_b["polar_order"].mean()),
            "polar_std": float(df_b["polar_order"].std(ddof=1)) if n_exp > 1 else 0.0,
            "nematic_aft_fov_mean": float(df_b["nematic_order_aft_fov"].mean()),
            "nematic_aft_fov_std": float(df_b["nematic_order_aft_fov"].std(ddof=1)) if n_exp > 1 else 0.0,
        })

    df_sum = pd.DataFrame(sum_rows)

    exp_csv = OUT_DIR / "global_nematic_polar_order_experiments.csv"
    sum_csv = OUT_DIR / "global_nematic_polar_order_summary.csv"
    df_exp.to_csv(exp_csv, index=False)
    df_sum.to_csv(sum_csv, index=False)

    print(f"Saved: {exp_csv} ({len(df_exp)} experiments)")
    print(f"Saved: {sum_csv} ({len(df_sum)} bead sizes)")
    print("\n=== Per-Experiment Matched FOV Orders ===")
    cols = [
        "bead_name", "exp_name", "nematic_order_aft_fov", "nematic_order",
        "polar_order", "n_frames_aft", "n_frames_used", "polar_source",
    ]
    print(df_exp[cols].to_string(index=False))
    print("\n=== Pooled Across All Experiments ===")
    for lbl, col in (
        ("S_AFT_FOV", "nematic_order_aft_fov"),
        ("S_flow_FOV", "nematic_order"),
        ("Phi_flow_FOV", "polar_order"),
    ):
        print(f"  {lbl:13s} = {df_exp[col].mean():.4f} +- {df_exp[col].std(ddof=1):.4f} (median={df_exp[col].median():.4f})")


if __name__ == "__main__":
    main()
