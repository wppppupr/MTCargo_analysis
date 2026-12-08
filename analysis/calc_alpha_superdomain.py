#!/usr/bin/env python3
"""
Compute super-domain dimensionless MSD diffusion exponents (alpha_WLS) and
particle-cluster bootstrap uncertainties on the cleansed active-cargo dataset,
saving `alpha_superdomain_vs_delta_u_prop_summary.csv` to NAS (or local fallback).
"""

from __future__ import annotations

import glob
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
for p in (str(REPO_ROOT), str(CURRENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from libs.experiment_cutoff import is_excluded_experiment  # noqa: E402
import verify_cos_decomposition as vcd  # noqa: E402
from calc_msd import concat_pooled_particles_dimensionless_MSD  # noqa: E402

NAS_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads"),
]
ROOT_DIR = next((p for p in NAS_CANDIDATES if p.exists()), REPO_ROOT)
OUT_DIR = (
    ROOT_DIR / "figure" / "msd"
    if any(p.exists() for p in NAS_CANDIDATES)
    else REPO_ROOT / "figure" / "msd"
)


def _first_existing(candidates: list[Path]) -> Path:
    return next((p for p in candidates if p.exists()), candidates[0])


def fit_alpha_from_binned_curve(
    t_arr: np.ndarray, msd_arr: np.ndarray, weights: np.ndarray | None = None
) -> float:
    """Fit power-law exponent alpha in log10-log10 space using optional WLS weights."""
    mask = np.isfinite(t_arr) & np.isfinite(msd_arr) & (t_arr > 0) & (msd_arr > 0)
    if weights is not None:
        mask = mask & np.isfinite(weights) & (weights > 0)
    if np.sum(mask) < 2:
        return float("nan")
    x = np.log10(t_arr[mask])
    y = np.log10(msd_arr[mask])
    if weights is not None:
        slope, _ = np.polyfit(x, y, 1, w=weights[mask])
    else:
        slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def bootstrap_ensemble_alpha_selected(
    df_dim_pool: pd.DataFrame,
    selected_t: np.ndarray,
    weights: np.ndarray,
    min_particles: int = 2,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float, float, int]:
    """Compute WLS alpha and particle-cluster bootstrap SEM / 95% CI on selected bins."""
    sub = df_dim_pool[df_dim_pool["t_tilde"].isin(selected_t)].copy()
    sub = sub.dropna(subset=["MSD_tilde"])
    sub = sub[sub["MSD_tilde"] > 0]
    if sub.empty:
        return np.nan, np.nan, np.nan, np.nan, 0

    pids = sub["unique_particle_id"].unique()
    n_p = len(pids)
    if n_p < min_particles:
        return np.nan, np.nan, np.nan, np.nan, n_p

    w_map = dict(zip(selected_t, weights))

    grp = sub.groupby("t_tilde")["MSD_tilde"].agg(["mean", "count"]).reset_index()
    grp = grp[grp["count"] >= min_particles].sort_values("t_tilde")
    w_grp = np.array([w_map[t] for t in grp["t_tilde"].values], dtype=float)
    alpha_point = fit_alpha_from_binned_curve(
        grp["t_tilde"].values, grp["mean"].values, weights=w_grp
    )

    piv = sub.pivot_table(
        index="unique_particle_id", columns="t_tilde", values="MSD_tilde", aggfunc="mean"
    )
    t_cols = piv.columns.values.astype(float)
    w_cols = np.array([w_map[t] for t in t_cols], dtype=float)
    mat = piv.values

    rng = np.random.default_rng(seed)
    boot_alphas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_p, size=n_p)
        sample = mat[idx, :]
        counts = np.sum(np.isfinite(sample), axis=0)
        valid_t = counts >= min_particles
        if np.sum(valid_t) < 2:
            continue
        means = np.nanmean(sample[:, valid_t], axis=0)
        a_b = fit_alpha_from_binned_curve(
            t_cols[valid_t], means, weights=w_cols[valid_t]
        )
        if np.isfinite(a_b):
            boot_alphas.append(a_b)

    boot_arr = np.asarray(boot_alphas, dtype=float)
    if len(boot_arr) == 0:
        return alpha_point, np.nan, np.nan, np.nan, n_p

    sem = float(np.std(boot_arr, ddof=1))
    ci_lo = float(np.percentile(boot_arr, 2.5))
    ci_hi = float(np.percentile(boot_arr, 97.5))
    return alpha_point, sem, ci_lo, ci_hi, n_p


def load_flow_and_xi_map() -> Dict[str, dict]:
    """Build per-experiment time-varying (u_inf(t), xi(t)) mapping from scratch caches."""
    flow_map: Dict[str, dict] = {}
    cache_ext = REPO_ROOT / "scratch" / "cargo_flow_profile_extended_cache.pkl"
    xi_win_cache = REPO_ROOT / "scratch" / "xi_time_window_cache_w200.pkl"

    df_ext = pd.read_pickle(cache_ext)
    for _, r in df_ext.iterrows():
        exp_name = Path(str(r["exp_dir"])).name
        uf = (
            np.asarray(r["u_inf_frames"], dtype=float)
            if "u_inf_frames" in r and r["u_inf_frames"] is not None
            else np.array([], dtype=float)
        )
        flow_map[exp_name] = {
            "u_inf_movie": float(r["u_inf"]),
            "u_inf_frames": uf,
            "xi_win_mid": np.array([], dtype=float),
            "xi_win_vals": np.array([], dtype=float),
        }

    with open(xi_win_cache, "rb") as f:
        df_xi = pickle.load(f)["win"]
    for exp_name, grp in df_xi.groupby("exp_dir"):
        grp = grp.sort_values("win_start")
        win_mid = 0.5 * (
            grp["win_start"].to_numpy(dtype=float) + grp["win_end"].to_numpy(dtype=float)
        )
        xi_vals = grp["xi_um"].to_numpy(dtype=float)
        flow_map.setdefault(
            str(exp_name),
            {"u_inf_movie": np.nan, "u_inf_frames": np.array([], dtype=float)},
        )
        flow_map[str(exp_name)]["xi_win_mid"] = win_mid
        flow_map[str(exp_name)]["xi_win_vals"] = xi_vals

    return flow_map


def count_cleansed_fovs_and_dates(bead_dir: Path) -> tuple[int, int]:
    """Count cleansed FOV directories (with beads_tracks.csv) and unique experiment dates."""
    files = sorted(glob.glob(str(bead_dir / "*" / "*" / "beads_tracks.csv")))
    dates: set[str] = set()
    fov_count = 0
    for fp in files:
        p = Path(fp)
        exp_name = p.parent.name
        if is_excluded_experiment(exp_name):
            continue
        dates.add(p.parent.parent.name)
        fov_count += 1
    return fov_count, len(dates)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    msd_csv = _first_existing([
        ROOT_DIR / "figure" / "msd" / "msd_dimensionless_summary.csv",
        REPO_ROOT / "figure" / "msd" / "msd_dimensionless_summary.csv",
    ])
    cos_csv = _first_existing([
        ROOT_DIR / "figure" / "cos_decomposition" / "cos_i_cargo_individual_stats.csv",
        REPO_ROOT / "figure" / "cos_decomposition" / "cos_i_cargo_individual_stats.csv",
    ])
    dpi_csv = _first_existing([
        ROOT_DIR / "figure" / "per_point_v_dot_u" / "data_processing_inequality_summary.csv",
        REPO_ROOT / "figure" / "per_point_v_dot_u" / "data_processing_inequality_summary.csv",
    ])

    df_dim_sum = pd.read_csv(msd_csv)
    df_cos = pd.read_csv(cos_csv)
    df_dpi = pd.read_csv(dpi_csv).set_index("bead_name")

    strict_set = set(
        (str(cid).rsplit("_", 1)[0], int(str(cid).rsplit("_", 1)[1]))
        for cid in df_cos["cargo_id"]
    )
    flow_map = load_flow_and_xi_map()

    dim_configs = {
        "beads06um": [4, 4, 4, 4],
        "beads1um": [4, 4, 4, 4],
        "beads3um": [4, 4, 4, 4],
        "beads5um": [4, 4, 4, 4],
        "beads7um": [4, 4, 4],
        "beads20um": [4, 4, 4],
    }

    rows = []
    for b_item in vcd.BEADS_INFO:
        bname = b_item["name"]
        d_um = float(b_item["diameter_um"])

        g_csv = df_dim_sum[df_dim_sum["bead_name"] == bname].sort_values("t_tilde")
        n_max = int(g_csv["n_active_particles"].max())
        sub_csv = g_csv[
            (g_csv["mean_msd_tilde"] >= 1.0)
            & (g_csv["n_active_particles"] >= 0.5 * n_max)
        ].copy()

        sig_y = sub_csv["boot_sem_msd_tilde"].values / (
            sub_csv["mean_msd_tilde"].values * np.log(10.0)
        )
        weights = 1.0 / np.maximum(sig_y, 1e-6)
        alpha_csv_wls = fit_alpha_from_binned_curve(
            sub_csv["t_tilde"].values, sub_csv["mean_msd_tilde"].values, weights=weights
        )

        df_dim_pool = concat_pooled_particles_dimensionless_MSD(
            ROOT_DIR / bname,
            dim_configs[bname],
            flow_map=flow_map,
            scale=0.11,
            apply_cutoff=True,
            strict_particles=strict_set,
            t_tilde_bins=np.geomspace(0.05, 80.0, 46),
        )
        df_dim_pool["t_key"] = df_dim_pool["t_tilde"].round(10)
        sel_keys = sub_csv["t_tilde"].round(10).values
        df_sel = df_dim_pool[df_dim_pool["t_key"].isin(sel_keys)].copy()
        selected_t = np.sort(df_sel["t_tilde"].unique())

        alpha_pt, alpha_sem, alpha_lo, alpha_hi, n_p_fit = (
            bootstrap_ensemble_alpha_selected(
                df_sel,
                selected_t=selected_t,
                weights=weights,
                min_particles=2,
                n_boot=1000,
                seed=42,
            )
        )

        assert np.isclose(alpha_pt, alpha_csv_wls, atol=1e-4), (
            f"{bname}: alpha_wls ({alpha_pt:.6f}) != alpha_wls_csv ({alpha_csv_wls:.6f})"
        )

        n_fov, n_dates = count_cleansed_fovs_and_dates(ROOT_DIR / bname)

        rows.append({
            "bead_name": bname,
            "label": b_item["label"],
            "diameter_um": d_um,
            "radius_um": float(b_item["radius_um"]),
            "rc_over_xi": float(df_dpi.loc[bname, "rc_over_xi"]),
            "rc_over_xi_sem": float(df_dpi.loc[bname, "rc_over_xi_sem"]),
            "n_fov": n_fov,
            "n_exp_days": n_dates,
            "n_exp_mt": int(df_dpi.loc[bname, "n_exp_mt"]),
            "n_trajectories_msd": n_max,
            "n_particles_fit": n_p_fit,
            "n_particles": n_p_fit,
            "t_tilde_min": float(sub_csv["t_tilde"].min()),
            "t_tilde_max": float(sub_csv["t_tilde"].max()),
            "n_bins": len(sub_csv),
            "alpha_wls": alpha_pt,
            "alpha_wls_csv": alpha_csv_wls,
            "alpha_sem": alpha_sem,
            "alpha_ci_lo": alpha_lo,
            "alpha_ci_hi": alpha_hi,
        })

    df_out = pd.DataFrame(rows).sort_values("diameter_um").reset_index(drop=True)
    out_csv = OUT_DIR / "alpha_superdomain_vs_delta_u_prop_summary.csv"
    df_out.to_csv(out_csv, index=False)

    print(f"Saved: {out_csv}")
    cols = [
        "bead_name", "diameter_um", "rc_over_xi", "n_exp_days", "n_fov",
        "n_trajectories_msd", "n_particles_fit", "t_tilde_min", "t_tilde_max",
        "n_bins", "alpha_wls", "alpha_sem", "alpha_ci_lo", "alpha_ci_hi",
    ]
    print(df_out[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
