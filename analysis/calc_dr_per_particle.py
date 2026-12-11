#!/usr/bin/env python3
"""
Export per-particle rotational diffusion coefficients D_r fitted from each
strict active cargo particle's individual MSAD curve (<(Delta theta)^2> = 2*D_r*dt + C)
using weighted least squares (WLS, weights = 1 / dt) over trajectories covering the
full 4-40 s fit window (10 points -> n = 64 particles, all D_r > 0).

Saves NAS-first CSV:
    /Volumes/data/Sasaki/MTsingleBeads/figure/msd/dr_per_particle.csv
(falls back to repo figure/msd/dr_per_particle.csv if NAS is unmounted).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.calc_msad import (  # noqa: E402
    BEADS_INFO,
    concat_pooled_particles_MSAD,
    find_default_root,
    fit_msad_diffusion,
)
from libs.experiment_cutoff import load_strict_active_particles  # noqa: E402

# Thermal Stokes-Einstein rotational diffusion factor in water at 25 C:
# k_B * T / (8 * pi * eta) ~ 4.11e-21 J / (8 * pi * 0.89e-3 Pa*s) = 0.1838 um^3/s
STOKES_EINSTEIN_UM3_S = 0.1838

NAS_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads"),
]
NAS_ROOT = next((p for p in NAS_CANDIDATES if p.exists()), None)
BASE_DIR = NAS_ROOT if NAS_ROOT is not None else REPO_ROOT
OUT_CSV = BASE_DIR / "figure" / "msd" / "dr_per_particle.csv"


def _fit_msad_wls(
    t_data: np.ndarray,
    y_data: np.ndarray,
    min_t: float = 4.0,
    max_t: float = 40.0,
    min_points: int = 10,
) -> tuple[float, float, float, int]:
    """Fit MSAD = 2 * D_r * dt + C via 1/dt-weighted linear regression."""
    mask = (
        (t_data >= min_t - 1e-6)
        & (t_data <= max_t + 1e-6)
        & (y_data > 0)
        & np.isfinite(y_data)
    )
    n_pts = int(np.sum(mask))
    if n_pts < min_points:
        return np.nan, np.nan, np.nan, n_pts

    t = t_data[mask]
    y = y_data[mask]
    w_sqrt = np.sqrt(1.0 / t)
    p = np.polyfit(t, y, 1, w=w_sqrt)
    m, c = float(p[0]), float(p[1])
    dr = m / 2.0
    resid = y - (m * t + c)
    w = 1.0 / t
    y_wbar = float(np.sum(w * y) / np.sum(w))
    ss_tot = float(np.sum(w * (y - y_wbar) ** 2))
    r2_w = float(1.0 - np.sum(w * resid ** 2) / ss_tot) if ss_tot > 0 else np.nan
    return dr, c, r2_w, n_pts


def main() -> None:
    root_dir = find_default_root()
    strict_set = load_strict_active_particles()
    if not strict_set:
        raise RuntimeError("No strict active particles loaded from load_strict_active_particles().")

    print(f"Root: {root_dir} | strict active particles: {len(strict_set)}")
    rows: list[dict] = []

    for b_conf in BEADS_INFO:
        b_name = b_conf["name"]
        d_um = float(b_conf["diameter_um"])
        rc_um = d_um / 2.0
        dr_se = STOKES_EINSTEIN_UM3_S / (rc_um ** 3)
        pool_df, _, _, _ = concat_pooled_particles_MSAD(
            root_dir / b_name,
            b_conf["intervals"],
            scale=0.11,
            alpha_threshold=0.5,
            max_tau_steps=100,
            strict_particles=strict_set,
        )

        for uid, grp in pool_df.groupby("unique_particle_id"):
            t_p = grp["lag time"].to_numpy(dtype=float)
            y_p = grp["MSAD"].to_numpy(dtype=float)

            dr40_wls, c40_wls, r2_40, n_pts40 = _fit_msad_wls(
                t_p, y_p, min_t=4.0, max_t=40.0, min_points=10
            )
            if not np.isfinite(dr40_wls):
                continue

            dr100_wls, _, _, _ = _fit_msad_wls(t_p, y_p, min_t=4.0, max_t=100.0, min_points=10)
            dr300_wls, _, _, _ = _fit_msad_wls(t_p, y_p, min_t=4.0, max_t=300.0, min_points=10)
            dr40_ols, _, _, _, _, _ = fit_msad_diffusion(t_p, y_p, min_t=4.0, max_t=40.0, min_points=10)

            rows.append({
                "bead_name": b_name,
                "diameter_um": d_um,
                "radius_um": rc_um,
                "unique_particle_id": str(uid),
                "particle": int(grp["particle"].iloc[0]),
                "n_pts_4_40s": n_pts40,
                "Dr_4_40s_rad2_s": float(dr40_wls),
                "Dr_4_40s_ols_rad2_s": float(dr40_ols),
                "C_4_40s_rad2": float(c40_wls),
                "r2_4_40s": float(r2_40),
                "Dr_4_100s_rad2_s": float(dr100_wls),
                "Dr_4_300s_rad2_s": float(dr300_wls),
                "Dr_SE_water_rad2_s": float(dr_se),
            })

    df_out = pd.DataFrame(rows).sort_values(["diameter_um", "unique_particle_id"]).reset_index(drop=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_CSV} ({len(df_out)} rows)")

    for b_name, grp in df_out.groupby("bead_name", sort=False):
        v = grp["Dr_4_40s_rad2_s"].to_numpy(dtype=float)
        sem = float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
        print(
            f"  {b_name:9s} ({grp['diameter_um'].iloc[0]:5.2f} um): "
            f"n={len(v):2d}, mean={np.mean(v):.4f}, sem={sem:.4f}, "
            f"median={np.median(v):.4f}, min={np.min(v):.4f}"
        )
    all_v = df_out["Dr_4_40s_rad2_s"].to_numpy(dtype=float)
    print(
        f"Pooled (n={len(all_v)}): median={np.median(all_v):.4f}, "
        f"IQR=[{np.percentile(all_v, 25):.4f}, {np.percentile(all_v, 75):.4f}], "
        f"min={np.min(all_v):.4f}"
    )


if __name__ == "__main__":
    main()
