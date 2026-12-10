#!/usr/bin/env python3
"""
Compute directional spatial orientation correlation lengths parallel (xi_par)
and perpendicular (xi_perp) to the global nematic director theta_nem(t) across
all 21 cleansed cargo-bead experiments via 2D Wiener-Khinchin FFT autocorrelation
on mt_flow_cache_s4_f5.h5.
"""

from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import pandas as pd
import scipy.fft

warnings.filterwarnings("ignore")

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
for p in (str(REPO_ROOT), str(CURRENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from libs.experiment_cutoff import get_cutoff_frame  # noqa: E402
from libs.hmm_flow_correlation import fit_flow_correlation_length  # noqa: E402
import verify_cos_decomposition as vcd  # noqa: E402

NAS_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads"),
]
ROOT_DIR = next((p for p in NAS_CANDIDATES if p.exists()), REPO_ROOT)
OUT_DIR = (
    ROOT_DIR / "figure" / "bg_angular_correlation"
    if any(p.exists() for p in NAS_CANDIDATES)
    else REPO_ROOT / "figure" / "bg_angular_correlation"
)

SCALE_UM_PER_PX = 0.11
STRIDE_S4 = 4
SCALE_S4_UM_PER_PX = SCALE_UM_PER_PX * STRIDE_S4  # 0.44 um/px
MAX_R_PX = 160  # 70.40 um
WEDGE_HALF_DEG = 15.0
WEDGE_SIN = float(np.sin(np.deg2rad(WEDGE_HALF_DEG)))


def _sector_radial_avg(
    G: np.ndarray, r_bin: np.ndarray, sector_mask: np.ndarray
) -> np.ndarray:
    """Compute radial bin averages 1..MAX_R_PX inside a directional sector."""
    rb = r_bin[sector_mask]
    gv = G[sector_mask]
    valid = (rb >= 1) & (rb <= MAX_R_PX) & np.isfinite(gv)
    if not np.any(valid):
        return np.full(MAX_R_PX, np.nan, dtype=np.float64)
    sums = np.bincount(rb[valid], weights=gv[valid], minlength=MAX_R_PX + 1)[1:]
    cnts = np.bincount(rb[valid], minlength=MAX_R_PX + 1)[1:]
    return np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)


def _fit_directional_xi(r_um: np.ndarray, mat_f: np.ndarray) -> dict:
    """Fit exponential decay length with 1/e cutoff from frame-by-distance matrix."""
    n_f = mat_f.shape[0]
    mean_c = np.nanmean(mat_f, axis=0)
    sem_c = (
        np.nanstd(mat_f, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(mat_f), axis=0).clip(min=1))
        if n_f > 1
        else np.zeros_like(mean_c)
    )
    df_c = pd.DataFrame({
        "distance_um": r_um,
        "mean_correlation": mean_c,
        "sem_correlation": sem_c,
    })
    res = fit_flow_correlation_length(
        df_c,
        min_fit_dist=0.0,
        max_fit_dist=70.0,
        min_corr_threshold=0.01,
        cutoff_ratio=1.0 / np.e,
    )
    return {
        "mean_c": mean_c,
        "sem_c": sem_c,
        "xi_um": float(res.get("xi_um", np.nan)),
        "xi_err_um": float(res.get("xi_err_um", np.nan)),
        "r2_log": float(res.get("r2_log", np.nan)),
        "amplitude": float(res.get("amplitude", np.nan)),
        "r_fit_min_um": float(res.get("r_fit_min_um", np.nan)),
        "r_fit_max_um": float(res.get("r_fit_max_um", np.nan)),
    }


def _process_experiment(task: tuple[dict, str]) -> dict:
    """Compute C_par, C_perp, C_iso curves and xi_par, xi_perp, xi_iso for one experiment."""
    b_info, ed_str = task
    ed = Path(ed_str)
    bname = b_info["name"]
    d_um = float(b_info["diameter_um"])
    r_um = float(b_info["radius_um"])
    cut = get_cutoff_frame(ed.name)

    c4_path = ed / "mt_flow_cache_s4_f5.h5"
    if not c4_path.exists():
        raise FileNotFoundError(f"Missing cache: {c4_path}")

    with h5py.File(c4_path, "r") as f:
        u = f["mx"][:].astype(np.float32)
        v = f["my"][:].astype(np.float32)
    if cut is not None:
        max_idx = (cut // 5) + 1
        u, v = u[:max_idx], v[:max_idx]

    n_f, H, W = u.shape
    tracks_by_frame: Dict[int, np.ndarray] = {}
    tracks_csv = ed / "beads_tracks.csv"
    r_mask_s4 = max(15.0, 2.5 * r_um / SCALE_UM_PER_PX) / STRIDE_S4
    r_mask_s4_sq = float(r_mask_s4 ** 2)
    if tracks_csv.exists():
        df_tr = pd.read_csv(tracks_csv, usecols=["frame", "x", "y"])
        if cut is not None:
            df_tr = df_tr[df_tr["frame"] <= cut]
        for frm, grp in df_tr.groupby("frame"):
            pts = np.column_stack([
                grp["y"].to_numpy(dtype=np.float32) / STRIDE_S4,
                grp["x"].to_numpy(dtype=np.float32) / STRIDE_S4,
            ])
            tracks_by_frame[int(frm)] = pts

    pH = scipy.fft.next_fast_len(H + MAX_R_PX + 2)
    pW = scipy.fft.next_fast_len(W + MAX_R_PX + 2)
    dy = np.arange(-MAX_R_PX, MAX_R_PX + 1)
    dx = np.arange(-MAX_R_PX, MAX_R_PX + 1)
    yy, xx = np.meshgrid(dy, dx, indexing="ij")
    r_bin = np.rint(np.hypot(yy, xx)).astype(np.int32)
    ang_r = np.arctan2(yy, xx)
    iy = dy % pH
    ix = dx % pW
    m_all = np.ones_like(r_bin, dtype=bool)
    grid_y, grid_x = np.ogrid[:H, :W]

    c_par_f = np.empty((n_f, MAX_R_PX), dtype=np.float64)
    c_perp_f = np.empty((n_f, MAX_R_PX), dtype=np.float64)
    c_iso_f = np.empty((n_f, MAX_R_PX), dtype=np.float64)
    valid_frames = 0

    for t in range(n_f):
        ut, vt = u[t], v[t]
        mag = np.hypot(ut, vt)
        m = mag > 1e-6
        pts = tracks_by_frame.get(t * 5)
        if pts is not None and len(pts) > 0:
            for py, px in pts:
                m &= ((grid_y - py) ** 2 + (grid_x - px) ** 2) > r_mask_s4_sq

        n_v = int(np.count_nonzero(m))
        if n_v < 100:
            continue

        safe_mag = np.where(m, mag, np.float32(1.0))
        uh = np.where(m, ut / safe_mag, np.float32(0.0))
        vh = np.where(m, vt / safe_mag, np.float32(0.0))

        uh_v = uh[m]
        vh_v = vh[m]
        ubx = float(np.mean(uh_v))
        uby = float(np.mean(vh_v))
        denom = max(1.0 - (ubx * ubx + uby * uby), 1e-4)
        th_nem = 0.5 * float(np.arctan2(np.mean(2.0 * uh_v * vh_v), np.mean(uh_v * uh_v - vh_v * vh_v)))

        dux = np.where(m, uh - ubx, np.float32(0.0))
        duy = np.where(m, vh - uby, np.float32(0.0))

        fx = scipy.fft.rfft2(dux, s=(pH, pW))
        fy = scipy.fft.rfft2(duy, s=(pH, pW))
        fm = scipy.fft.rfft2(m.astype(np.float32), s=(pH, pW))
        num = scipy.fft.irfft2(fx.real ** 2 + fx.imag ** 2 + fy.real ** 2 + fy.imag ** 2, s=(pH, pW))
        cnt = scipy.fft.irfft2(fm.real ** 2 + fm.imag ** 2, s=(pH, pW))
        G = num[np.ix_(iy, ix)] / (np.maximum(cnt[np.ix_(iy, ix)], 1.0) * denom)

        dphi = ang_r - th_nem
        m_par = np.abs(np.sin(dphi)) <= WEDGE_SIN
        m_perp = np.abs(np.cos(dphi)) <= WEDGE_SIN

        c_par_f[valid_frames] = _sector_radial_avg(G, r_bin, m_par)
        c_perp_f[valid_frames] = _sector_radial_avg(G, r_bin, m_perp)
        c_iso_f[valid_frames] = _sector_radial_avg(G, r_bin, m_all)
        valid_frames += 1

    c_par_f = c_par_f[:valid_frames]
    c_perp_f = c_perp_f[:valid_frames]
    c_iso_f = c_iso_f[:valid_frames]
    r_um_grid = np.arange(1, MAX_R_PX + 1, dtype=np.float64) * SCALE_S4_UM_PER_PX

    fit_par = _fit_directional_xi(r_um_grid, c_par_f)
    fit_perp = _fit_directional_xi(r_um_grid, c_perp_f)
    fit_iso = _fit_directional_xi(r_um_grid, c_iso_f)

    ratio = (
        fit_par["xi_um"] / fit_perp["xi_um"]
        if (np.isfinite(fit_par["xi_um"]) and np.isfinite(fit_perp["xi_um"]) and fit_perp["xi_um"] > 0)
        else np.nan
    )

    print(
        f"  [{bname:9s} | {ed.name:16s}] n_f={valid_frames:3d} "
        f"xi_par={fit_par['xi_um']:5.2f} (R2={fit_par['r2_log']:.3f}) "
        f"xi_perp={fit_perp['xi_um']:4.2f} (R2={fit_perp['r2_log']:.3f}) "
        f"ratio={ratio:.2f}",
        flush=True,
    )

    return {
        "row": {
            "bead_name": bname,
            "diameter_um": d_um,
            "exp_dir": ed.name,
            "n_frames": valid_frames,
            "wedge_half_deg": WEDGE_HALF_DEG,
            "xi_par_um": fit_par["xi_um"],
            "xi_par_err_um": fit_par["xi_err_um"],
            "xi_par_r2_log": fit_par["r2_log"],
            "xi_par_amp": fit_par["amplitude"],
            "xi_par_fit_min_um": fit_par["r_fit_min_um"],
            "xi_par_fit_max_um": fit_par["r_fit_max_um"],
            "xi_perp_um": fit_perp["xi_um"],
            "xi_perp_err_um": fit_perp["xi_err_um"],
            "xi_perp_r2_log": fit_perp["r2_log"],
            "xi_perp_amp": fit_perp["amplitude"],
            "xi_perp_fit_min_um": fit_perp["r_fit_min_um"],
            "xi_perp_fit_max_um": fit_perp["r_fit_max_um"],
            "xi_iso_um": fit_iso["xi_um"],
            "xi_iso_err_um": fit_iso["xi_err_um"],
            "xi_iso_r2_log": fit_iso["r2_log"],
            "xi_iso_amp": fit_iso["amplitude"],
            "xi_iso_fit_min_um": fit_iso["r_fit_min_um"],
            "xi_iso_fit_max_um": fit_iso["r_fit_max_um"],
            "anisotropy_ratio": ratio,
        },
        "r_um": r_um_grid,
        "c_par": fit_par["mean_c"],
        "c_par_sem": fit_par["sem_c"],
        "c_perp": fit_perp["mean_c"],
        "c_perp_sem": fit_perp["sem_c"],
        "c_iso": fit_iso["mean_c"],
        "c_iso_sem": fit_iso["sem_c"],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[dict, str]] = []
    for b_info in vcd.BEADS_INFO:
        for ed in vcd.find_experiment_dirs(ROOT_DIR, b_info["name"]):
            tasks.append((b_info, str(ed)))

    print(f"Computing directional correlation lengths (wedge +/-{WEDGE_HALF_DEG:.0f} deg) for {len(tasks)} experiments...")
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_process_experiment, tasks))

    df_exp = pd.DataFrame([r["row"] for r in results])
    r_um = results[0]["r_um"]

    # Summary per bead size + pooled row
    def _agg_block(sub: pd.DataFrame, bname: str, d_um: float) -> dict:
        n = len(sub)
        dd = 1 if n > 1 else 0
        sq = np.sqrt(n) if n > 0 else 1.0
        out = {"bead_name": bname, "diameter_um": d_um, "n_experiments": n}
        for col, prefix in (
            ("xi_par_um", "xi_par"),
            ("xi_perp_um", "xi_perp"),
            ("xi_iso_um", "xi_iso"),
            ("anisotropy_ratio", "ratio"),
        ):
            vals = sub[col].to_numpy(dtype=float)
            out[f"{prefix}_mean"] = float(np.mean(vals))
            sd = float(np.std(vals, ddof=dd)) if n > 1 else 0.0
            out[f"{prefix}_sd"] = sd
            out[f"{prefix}_sem"] = float(sd / sq)
        return out

    sum_rows = []
    for b_info in vcd.BEADS_INFO:
        sub = df_exp[df_exp["bead_name"] == b_info["name"]]
        sum_rows.append(_agg_block(sub, b_info["name"], float(b_info["diameter_um"])))
    sum_rows.append(_agg_block(df_exp, "pooled", np.nan))
    df_sum = pd.DataFrame(sum_rows)

    # Curves CSV per bead size + pooled
    c_par_all = np.vstack([r["c_par"] for r in results])
    c_perp_all = np.vstack([r["c_perp"] for r in results])
    c_iso_all = np.vstack([r["c_iso"] for r in results])

    curve_rows = []
    groups: list[tuple[str, float, np.ndarray]] = []
    for b_info in vcd.BEADS_INFO:
        idx = df_exp.index[df_exp["bead_name"] == b_info["name"]].to_numpy()
        groups.append((b_info["name"], float(b_info["diameter_um"]), idx))
    groups.append(("pooled", np.nan, df_exp.index.to_numpy()))

    for grp_name, d_um, idx in groups:
        n = len(idx)
        sq = np.sqrt(n) if n > 1 else 1.0
        for j, dist in enumerate(r_um):
            row_c = {
                "bead_name": grp_name,
                "diameter_um": d_um,
                "distance_um": float(dist),
                "n_experiments": n,
            }
            for cname, mat in (("c_par", c_par_all), ("c_perp", c_perp_all), ("c_iso", c_iso_all)):
                arr = mat[idx, j]
                row_c[f"{cname}_mean"] = float(np.nanmean(arr))
                row_c[f"{cname}_sem"] = float(np.nanstd(arr, ddof=1) / sq) if n > 1 else 0.0
            curve_rows.append(row_c)
    df_cur = pd.DataFrame(curve_rows)

    # Per-experiment directional correlation curves CSV
    exp_curve_chunks = []
    for res in results:
        row_meta = res["row"]
        exp_curve_chunks.append(pd.DataFrame({
            "bead_name": row_meta["bead_name"],
            "diameter_um": row_meta["diameter_um"],
            "exp_dir": row_meta["exp_dir"],
            "distance_um": res["r_um"],
            "c_par_mean": res["c_par"],
            "c_par_sem": res["c_par_sem"],
            "c_perp_mean": res["c_perp"],
            "c_perp_sem": res["c_perp_sem"],
            "c_iso_mean": res["c_iso"],
            "c_iso_sem": res["c_iso_sem"],
        }))
    df_exp_cur = pd.concat(exp_curve_chunks, ignore_index=True)

    exp_csv = OUT_DIR / "bg_angular_correlation_anisotropy_per_experiment.csv"
    sum_csv = OUT_DIR / "bg_angular_correlation_anisotropy_summary.csv"
    cur_csv = OUT_DIR / "bg_angular_correlation_anisotropy_curves.csv"
    exp_cur_csv = OUT_DIR / "bg_angular_correlation_anisotropy_exp_curves.csv"
    df_exp.to_csv(exp_csv, index=False)
    df_sum.to_csv(sum_csv, index=False)
    df_cur.to_csv(cur_csv, index=False)
    df_exp_cur.to_csv(exp_cur_csv, index=False)

    print(f"\nSaved: {exp_csv}\nSaved: {sum_csv}\nSaved: {cur_csv}\nSaved: {exp_cur_csv}")
    print("\n=== Directional Correlation Length Summary ===")
    print(df_sum.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
