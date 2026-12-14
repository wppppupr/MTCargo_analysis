#!/usr/bin/env python3
"""
Compute super-domain dimensional MSD diffusion exponents (alpha_WLS) and
particle-cluster bootstrap uncertainties on the cleansed active-cargo dataset,
saving `alpha_dimensional_superdomain_summary.csv`.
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
for p in (str(REPO_ROOT), str(CURRENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import verify_cos_decomposition as vcd  # noqa: E402
from calc_alpha_superdomain import (  # noqa: E402
    count_cleansed_fovs_and_dates,
    fit_alpha_from_binned_curve,
)
from calc_msd import concat_pooled_particles_MSD  # noqa: E402

NAS_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads"),
]
ROOT_DIR = next((p for p in NAS_CANDIDATES if p.exists()), REPO_ROOT)
OUT_DIRS = [REPO_ROOT / "figure" / "msd"]
if any(p.exists() for p in NAS_CANDIDATES):
    OUT_DIRS.append(ROOT_DIR / "figure" / "msd")


def _first_existing(candidates: list[Path]) -> Path:
    return next((p for p in candidates if p.exists()), candidates[0])


def interpolate_msd_onto_geom_grid(
    df_pool: pd.DataFrame, centers: np.ndarray
) -> pd.DataFrame:
    """Interpolate each particle's MSD(dt) in log10-log10 space without extrapolation."""
    records: list[tuple[str, float, float]] = []
    for pid, grp in df_pool.groupby("unique_particle_id"):
        grp = grp[(grp["lag time"] > 0) & (grp["MSD"] > 0)].sort_values("lag time")
        if len(grp) < 2:
            continue
        t_raw = grp["lag time"].to_numpy(dtype=float)
        m_raw = grp["MSD"].to_numpy(dtype=float)
        in_range = (centers >= t_raw.min()) & (centers <= t_raw.max())
        if not np.any(in_range):
            continue
        vals = 10.0 ** np.interp(
            np.log10(centers[in_range]), np.log10(t_raw), np.log10(m_raw)
        )
        for tc, mv in zip(centers[in_range], vals):
            records.append((str(pid), float(tc), float(mv)))
    return pd.DataFrame(records, columns=["unique_particle_id", "lag_s", "MSD_um2"])


def bootstrap_dimensional_alpha(
    mat_sel: np.ndarray,
    t_cols: np.ndarray,
    weights: np.ndarray,
    min_particles: int = 2,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float, float, int]:
    """Compute WLS alpha and particle-cluster bootstrap SEM / 95% CI."""
    keep_p = np.any(np.isfinite(mat_sel), axis=1)
    mat_fit = mat_sel[keep_p]
    n_p = int(mat_fit.shape[0])
    if n_p < min_particles:
        return np.nan, np.nan, np.nan, np.nan, n_p

    alpha_point = fit_alpha_from_binned_curve(
        t_cols, np.nanmean(mat_fit, axis=0), weights=weights
    )

    rng = np.random.default_rng(seed)
    boot_alphas: list[float] = []
    for _ in range(n_boot):
        sample = mat_fit[rng.integers(0, n_p, size=n_p), :]
        valid_t = np.sum(np.isfinite(sample), axis=0) >= min_particles
        if np.sum(valid_t) < 2:
            continue
        a_b = fit_alpha_from_binned_curve(
            t_cols[valid_t],
            np.nanmean(sample[:, valid_t], axis=0),
            weights=weights[valid_t],
        )
        if np.isfinite(a_b):
            boot_alphas.append(a_b)

    boot_arr = np.asarray(boot_alphas, dtype=float)
    if len(boot_arr) == 0:
        return alpha_point, np.nan, np.nan, np.nan, n_p
    return (
        alpha_point,
        float(np.std(boot_arr, ddof=1)),
        float(np.percentile(boot_arr, 2.5)),
        float(np.percentile(boot_arr, 97.5)),
        n_p,
    )


def main() -> None:
    cos_csv = _first_existing([
        ROOT_DIR / "figure" / "cos_decomposition" / "cos_i_cargo_individual_stats.csv",
        REPO_ROOT / "figure" / "cos_decomposition" / "cos_i_cargo_individual_stats.csv",
    ])
    aniso_csv = _first_existing([
        ROOT_DIR / "figure" / "bg_angular_correlation" / "bg_angular_correlation_anisotropy_summary.csv",
        REPO_ROOT / "figure" / "bg_angular_correlation" / "bg_angular_correlation_anisotropy_summary.csv",
    ])

    df_cos = pd.read_csv(cos_csv)
    strict_set = {
        (str(cid).rsplit("_", 1)[0], int(str(cid).rsplit("_", 1)[1]))
        for cid in df_cos["cargo_id"]
    }

    df_aniso = pd.read_csv(aniso_csv).set_index("bead_name")
    xi_perp_pooled = float(df_aniso.loc["pooled", "xi_perp_mean"])
    msd_thresh = xi_perp_pooled**2

    dim_configs = {
        "beads06um": [4, 4, 4, 4],
        "beads1um": [4, 4, 4, 4],
        "beads3um": [4, 4, 4, 4],
        "beads5um": [4, 4, 4, 4],
        "beads7um": [4, 4, 4],
        "beads20um": [4, 4, 4],
    }

    edges = np.geomspace(4.0, 1000.0, 46)
    centers = np.sqrt(edges[:-1] * edges[1:])

    rows = []
    for b_item in vcd.BEADS_INFO:
        bname = b_item["name"]
        d_um = float(b_item["diameter_um"])

        res = concat_pooled_particles_MSD(
            ROOT_DIR / bname,
            dim_configs[bname],
            scale=0.11,
            alpha_threshold=0.5,
            apply_cutoff=True,
            strict_particles=strict_set,
        )
        df_pool = res[0] if isinstance(res, tuple) else res
        df_bin = interpolate_msd_onto_geom_grid(df_pool, centers)
        piv = df_bin.pivot_table(
            index="unique_particle_id", columns="lag_s", values="MSD_um2", aggfunc="mean"
        )
        t_all = piv.columns.to_numpy(dtype=float)
        mat_all = piv.to_numpy(dtype=float)
        counts_all = np.sum(np.isfinite(mat_all), axis=0)
        means_all = np.nanmean(mat_all, axis=0)

        n_max = int(np.max(counts_all))
        rng0 = np.random.default_rng(42)
        bmeans = np.empty((1000, mat_all.shape[1]), dtype=float)
        for k in range(1000):
            s = mat_all[rng0.integers(0, mat_all.shape[0], size=mat_all.shape[0]), :]
            bmeans[k] = np.nanmean(s, axis=0)
        bsem = np.nanstd(bmeans, axis=0, ddof=1)

        sel = (means_all >= msd_thresh) & (counts_all >= 0.5 * n_max) & (counts_all >= 2)
        t_sel = t_all[sel]
        sig_y = bsem[sel] / (means_all[sel] * np.log(10.0))
        weights = 1.0 / np.maximum(sig_y, 1e-6)

        alpha_pt, alpha_sem, ci_lo, ci_hi, n_fit = bootstrap_dimensional_alpha(
            mat_all[:, sel], t_sel, weights, min_particles=2, n_boot=1000, seed=42
        )

        fov_cnt, date_cnt = count_cleansed_fovs_and_dates(ROOT_DIR / bname)
        xi_perp_cond = float(df_aniso.loc[bname, "xi_perp_mean"])

        rows.append(
            {
                "bead_name": bname,
                "label": f"{d_um:.2f} um" if d_um < 20 else "20.0 um",
                "diameter_um": d_um,
                "radius_um": d_um / 2.0,
                "xi_perp_pooled_um": xi_perp_pooled,
                "two_rc_over_xi_perp_pooled": d_um / xi_perp_pooled,
                "xi_perp_cond_um": xi_perp_cond,
                "two_rc_over_xi_perp_cond": d_um / xi_perp_cond,
                "n_fov": fov_cnt,
                "n_exp_days": date_cnt,
                "n_trajectories_msd": int(df_pool["unique_particle_id"].nunique()),
                "n_particles_fit": n_fit,
                "dt_min_s": float(t_sel[0]),
                "dt_max_s": float(t_sel[-1]),
                "n_bins": int(len(t_sel)),
                "alpha_wls": alpha_pt,
                "alpha_sem": alpha_sem,
                "alpha_ci_lo": ci_lo,
                "alpha_ci_hi": ci_hi,
            }
        )

    out_df = pd.DataFrame(rows)
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "alpha_dimensional_superdomain_summary.csv"
        out_df.to_csv(out_path, index=False)
        print(f"Saved: {out_path}")

    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
