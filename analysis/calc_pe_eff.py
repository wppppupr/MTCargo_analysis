#!/usr/bin/env python3
"""
Compute the unified, zero-fitting co-moving MT-flow-frame pseudo-Péclet number
    Pe_eff(tau) = <L_par(tau)> / sigma_perp(tau)
across lags M = 1..75 (tau = 4..300 s) from the 66 cleansed active cargo
trajectories in scratch/contrast_inst_cache.pkl (dt = 4 s, 0.11 um/px), with
particle-cluster bootstrap uncertainty bands (B = 1000).

Outputs NAS-first CSVs:
  - /Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/pe_eff_summary.csv        (tau = 4 s)
  - /Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/pe_eff_vs_tau_summary.csv (tau = 4..300 s)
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

from libs.experiment_cutoff import is_excluded_experiment, is_excluded_particle  # noqa: E402

SCALE_UM_PER_PX = 0.11
DT_S = 4.0
M_MAX = 75  # 300 s
N_BOOT = 1000
ORDER_BEADS = ["beads06um", "beads1um", "beads3um", "beads7um", "beads5um", "beads20um"]

NAS_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads"),
]
NAS_ROOT = next((p for p in NAS_CANDIDATES if p.exists()), None)
BASE_DIR = NAS_ROOT if NAS_ROOT is not None else REPO_ROOT
OUT_CSV = BASE_DIR / "figure" / "per_point_v_dot_u" / "pe_eff_summary.csv"
OUT_TAU_CSV = BASE_DIR / "figure" / "per_point_v_dot_u" / "pe_eff_vs_tau_summary.csv"

INST_CACHE = REPO_ROOT / "scratch" / "contrast_inst_cache.pkl"

DELTA_U_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/per_point_delta_U_vs_rc_xi.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/per_point_delta_U_vs_rc_xi.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/per_point_delta_U_vs_rc_xi.csv"),
    REPO_ROOT / "figure" / "per_point_v_dot_u" / "per_point_delta_U_vs_rc_xi.csv",
]
ANISO_EXP_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_per_experiment.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_per_experiment.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_per_experiment.csv"),
    REPO_ROOT / "figure" / "bg_angular_correlation" / "bg_angular_correlation_anisotropy_per_experiment.csv",
]


def _resolve_existing(candidates: list[Path]) -> Path | None:
    return next((p for p in candidates if p.exists()), None)


def _window_stats_for_particle(pa: np.ndarray, pe: np.ndarray, m: int) -> tuple[int, float, float, float]:
    """Return (n_win, sum_lp, sum_lt, sum_lt2) for contiguous m-step windows."""
    if len(pa) < m:
        return 0, 0.0, 0.0, 0.0
    ok_v = np.isfinite(pa) & np.isfinite(pe)
    cs_ok = np.concatenate([[0], np.cumsum(ok_v, dtype=int)])
    cs_pa = np.concatenate([[0.0], np.cumsum(np.where(ok_v, pa, 0.0))])
    cs_pe = np.concatenate([[0.0], np.cumsum(np.where(ok_v, pe, 0.0))])
    win_ok = (cs_ok[m:] - cs_ok[:-m]) == m
    if not np.any(win_ok):
        return 0, 0.0, 0.0, 0.0
    lp = (cs_pa[m:] - cs_pa[:-m])[win_ok]
    lt = (cs_pe[m:] - cs_pe[:-m])[win_ok]
    return int(len(lp)), float(lp.sum()), float(lt.sum()), float(np.dot(lt, lt))


def main() -> None:
    if not INST_CACHE.exists():
        raise FileNotFoundError(f"Missing {INST_CACHE}")

    df_raw = pd.read_pickle(INST_CACHE)
    df_raw = df_raw[~df_raw["exp_dir"].astype(str).apply(is_excluded_experiment)].copy()
    df_raw = df_raw[~df_raw.apply(lambda r: is_excluded_particle(str(r["exp_dir"]), r["particle"]), axis=1)].copy()
    df_raw["pid_key"] = df_raw["exp_dir"].astype(str) + "_" + df_raw["particle"].astype(str)

    dx = df_raw["cargo_dx"].to_numpy(dtype=float) * SCALE_UM_PER_PX
    dy = df_raw["cargo_dy"].to_numpy(dtype=float) * SCALE_UM_PER_PX
    fu = df_raw["flow_u"].to_numpy(dtype=float)
    fv = df_raw["flow_v"].to_numpy(dtype=float)
    fmag = np.hypot(fu, fv)
    ok = np.isfinite(dx) & np.isfinite(dy) & (fmag > 1e-8)

    df = df_raw[ok].copy()
    ux = fu[ok] / fmag[ok]
    uy = fv[ok] / fmag[ok]
    df["dr_par_um"] = dx[ok] * ux + dy[ok] * uy
    df["dr_perp_um"] = -dx[ok] * uy + dy[ok] * ux

    du_path = _resolve_existing(DELTA_U_CANDIDATES)
    rc_map: dict[str, tuple[float, float]] = {}
    if du_path is not None:
        df_du = pd.read_csv(du_path)
        for _, r in df_du.iterrows():
            rc_map[str(r["bead_name"])] = (
                float(r["rc_over_xi"]),
                float(r["rc_over_xi_sem"]) if "rc_over_xi_sem" in df_du.columns else np.nan,
            )

    aniso_path = _resolve_existing(ANISO_EXP_CANDIDATES)
    xp_map: dict[str, tuple[float, float]] = {}
    if aniso_path is not None:
        df_a = pd.read_csv(aniso_path)
        df_a["d_over_xi_perp"] = df_a["diameter_um"].astype(float) / df_a["xi_perp_um"].astype(float)
        for bname, grp in df_a.groupby("bead_name"):
            vals = grp["d_over_xi_perp"].to_numpy(dtype=float)
            n_exp = len(vals)
            xp_map[str(bname)] = (
                float(np.mean(vals)),
                float(np.std(vals, ddof=1) / np.sqrt(n_exp)) if n_exp > 1 else 0.0,
            )

    rng = np.random.default_rng(42)
    rows_1step: list[dict] = []
    rows_tau: list[dict] = []
    lags_m = np.arange(1, M_MAX + 1, dtype=int)

    for bname in ORDER_BEADS:
        sub = df[df["bead_name"] == bname]
        if sub.empty:
            continue
        diam_um = float(sub["diameter_um"].iloc[0])
        n_exps = int(sub["exp_dir"].nunique())

        # Frame-indexed step arrays per active particle trajectory
        p_arrs: list[tuple[np.ndarray, np.ndarray]] = []
        p_steps: list[tuple[np.ndarray, np.ndarray]] = []
        for _, g in sub.groupby("pid_key"):
            g = g.sort_values("frame")
            f = g["frame"].to_numpy(dtype=int)
            pa_s = g["dr_par_um"].to_numpy(dtype=float)
            pe_s = g["dr_perp_um"].to_numpy(dtype=float)
            p_steps.append((pa_s, pe_s))

            f0, f1 = int(f.min()), int(f.max())
            L = f1 - f0 + 1
            pa_grid = np.full(L, np.nan)
            pe_grid = np.full(L, np.nan)
            pa_grid[f - f0] = pa_s
            pe_grid[f - f0] = pe_s
            p_arrs.append((pa_grid, pe_grid))

        n_particles = len(p_arrs)
        boot_idx = rng.integers(0, n_particles, size=(N_BOOT, n_particles))

        # 1-step (M = 1, dt = 4 s) primary + isotropic diagnostics
        par_all = np.concatenate([p[0] for p in p_steps])
        perp_all = np.concatenate([p[1] for p in p_steps])
        v_eff_dt = float(np.mean(par_all))
        v_eff_um_s = v_eff_dt / DT_S
        sigma_par = float(np.std(par_all, ddof=1))
        sigma_perp = float(np.std(perp_all, ddof=1))
        sigma_iso = float(np.sqrt(0.5 * (sigma_par ** 2 + sigma_perp ** 2)))
        pe_eff_1 = float(v_eff_dt / sigma_perp) if sigma_perp > 0 else np.nan
        pe_eff_iso = float(v_eff_dt / sigma_iso) if sigma_iso > 0 else np.nan

        boot_pe1 = np.full(N_BOOT, np.nan)
        boot_pe_iso = np.full(N_BOOT, np.nan)
        boot_veff = np.full(N_BOOT, np.nan)
        boot_sperp = np.full(N_BOOT, np.nan)
        for k in range(N_BOOT):
            idx = boot_idx[k]
            pa = np.concatenate([p_steps[i][0] for i in idx])
            pe = np.concatenate([p_steps[i][1] for i in idx])
            mu_k = float(np.mean(pa))
            sp_k = float(np.std(pe, ddof=1))
            si_k = float(np.sqrt(0.5 * (np.var(pa, ddof=1) + sp_k ** 2)))
            boot_veff[k] = mu_k
            boot_sperp[k] = sp_k
            boot_pe1[k] = (mu_k / sp_k) if sp_k > 0 else np.nan
            boot_pe_iso[k] = (mu_k / si_k) if si_k > 0 else np.nan

        rc_xi, rc_xi_sem = rc_map.get(bname, (float(sub["rc_over_xi"].mean()), np.nan))
        dxp_mean, dxp_sem = xp_map.get(bname, (np.nan, np.nan))

        rows_1step.append({
            "bead_name": bname,
            "diameter_um": diam_um,
            "rc_over_xi": rc_xi,
            "rc_over_xi_sem": rc_xi_sem,
            "d_over_xi_perp_mean": dxp_mean,
            "d_over_xi_perp_sem": dxp_sem,
            "n_experiments": n_exps,
            "n_particles": n_particles,
            "n_steps": int(len(par_all)),
            "dt_s": DT_S,
            "v_eff_dt_um": v_eff_dt,
            "v_eff_dt_ci_low": float(np.nanpercentile(boot_veff, 2.5)),
            "v_eff_dt_ci_high": float(np.nanpercentile(boot_veff, 97.5)),
            "v_eff_um_s": v_eff_um_s,
            "sigma_perp_um": sigma_perp,
            "sigma_perp_ci_low": float(np.nanpercentile(boot_sperp, 2.5)),
            "sigma_perp_ci_high": float(np.nanpercentile(boot_sperp, 97.5)),
            "sigma_par_um": sigma_par,
            "sigma_iso_um": sigma_iso,
            "pe_eff": pe_eff_1,
            "pe_eff_ci_low": float(np.nanpercentile(boot_pe1, 2.5)),
            "pe_eff_ci_high": float(np.nanpercentile(boot_pe1, 97.5)),
            "pe_eff_p16": float(np.nanpercentile(boot_pe1, 15.865)),
            "pe_eff_p84": float(np.nanpercentile(boot_pe1, 84.135)),
            "pe_eff_iso": pe_eff_iso,
            "pe_eff_iso_ci_low": float(np.nanpercentile(boot_pe_iso, 2.5)),
            "pe_eff_iso_ci_high": float(np.nanpercentile(boot_pe_iso, 97.5)),
        })

        # Multi-lag M = 1..75 (tau = 4..300 s) sliding-window Pe_eff(tau) = <L_par(tau)> / sigma_perp(tau)
        for m_val in lags_m:
            st = np.array([_window_stats_for_particle(pa_g, pe_g, int(m_val)) for pa_g, pe_g in p_arrs])
            N, S1, T1, T2 = st.sum(axis=0)
            if N <= 1:
                continue
            mean_lp = float(S1 / N)
            var_lt = float(max(1e-12, (T2 - (T1 * T1) / N) / (N - 1)))
            sig_perp = float(np.sqrt(var_lt))
            pe_m = float(mean_lp / sig_perp)

            bs = st[boot_idx].sum(axis=1)
            bN, bS1, bT1, bT2 = bs[:, 0], bs[:, 1], bs[:, 2], bs[:, 3]
            valid_b = bN > 1
            bpe = np.full(N_BOOT, np.nan)
            bmu = bS1[valid_b] / bN[valid_b]
            bsd = np.sqrt(np.maximum(1e-12, (bT2[valid_b] - (bT1[valid_b] ** 2) / bN[valid_b]) / (bN[valid_b] - 1.0)))
            bpe[valid_b] = bmu / bsd

            rows_tau.append({
                "bead_name": bname,
                "diameter_um": diam_um,
                "lag_frames": int(m_val),
                "lag_time_s": float(m_val * DT_S),
                "n_particles": n_particles,
                "n_windows": int(N),
                "mean_l_par_um": mean_lp,
                "sigma_l_perp_um": sig_perp,
                "pe_eff": pe_m,
                "pe_eff_p16": float(np.nanpercentile(bpe, 15.865)),
                "pe_eff_p84": float(np.nanpercentile(bpe, 84.135)),
                "pe_eff_ci_low": float(np.nanpercentile(bpe, 2.5)),
                "pe_eff_ci_high": float(np.nanpercentile(bpe, 97.5)),
            })

    df_out = pd.DataFrame(rows_1step)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"Saved: {OUT_CSV} ({len(df_out)} rows)")
    cols_show = [
        "bead_name", "diameter_um", "d_over_xi_perp_mean", "n_particles",
        "v_eff_dt_um", "sigma_perp_um", "pe_eff", "pe_eff_ci_low", "pe_eff_ci_high",
    ]
    print(df_out[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    df_tau = pd.DataFrame(rows_tau)
    OUT_TAU_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_tau.to_csv(OUT_TAU_CSV, index=False)
    print(f"\nSaved: {OUT_TAU_CSV} ({len(df_tau)} rows)")


if __name__ == "__main__":
    main()
