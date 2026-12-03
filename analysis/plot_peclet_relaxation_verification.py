#!/usr/bin/env python3
"""
plot_peclet_relaxation_verification.py

Verify the connection between macroscopic (long-time) Péclet number
Pe_eff = sqrt(MSD_tail / MSD_zero), microscopic (1-step) Péclet number
Pe_dt = sqrt((4 / pi) * D_KL), and cargo slow relaxation time tau_v^slow.

Outputs:
  - figure/msd/peclet_relaxation_verification.{png,svg}
  - figure/msd/peclet_relaxation_summary.csv
"""

import sys
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore")

CURRENT_DIR = Path(__file__).resolve().parent.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from libs.experiment_cutoff import is_excluded_experiment, is_excluded_particle
from analysis.calc_msd_from_kl_and_relaxation import (
    DT,
    DPI_CSV,
    INST_CACHE,
    INT_MAX_K,
    M_MAX,
    N_BOOT,
    ORDER_BEADS,
    compute_per_cargo_pair_arrays,
    eval_gk_msd,
    fmt_diam,
    integral_tau,
    r2_log10,
    setup_matplotlib,
)
OUT_DIR = CURRENT_DIR / "figure" / "msd"
M_EVAL = 60  # T = 240 s

# Matches fignimble/style.py (cividis_r palette + bead markers)
CIVIDIS_R = ["#dfca57", "#afa471", "#838179", "#5c616e", "#2e416d", "#00224e"]
BEAD_STYLE = {
    "beads06um": (CIVIDIS_R[0], "o"),
    "beads1um":  (CIVIDIS_R[1], "^"),
    "beads3um":  (CIVIDIS_R[2], "s"),
    "beads5um":  (CIVIDIS_R[3], "p"),
    "beads7um":  (CIVIDIS_R[4], "h"),
    "beads20um": (CIVIDIS_R[5], "D"),
}


def finite_time_ou_gain(m_eval: int, tau_p: float, dt: float = DT) -> float:
    """Finite-time Green-Kubo amplification factor g(M, tau_p) = (2/M) sum (M-k) exp(-k dt / tau_p)."""
    if not np.isfinite(tau_p) or tau_p <= 0.0 or m_eval <= 1:
        return 0.0
    ks = np.arange(1, m_eval, dtype=float)
    return float((2.0 / m_eval) * np.sum((m_eval - ks) * np.exp(-ks * dt / tau_p)))


def compute_metrics() -> pd.DataFrame:
    """Load cached particle trajectories and DPI summary, returning per-bead Péclet & relaxation metrics."""
    df_inst = pd.read_pickle(INST_CACHE)
    df_inst = df_inst[~df_inst["exp_dir"].astype(str).apply(is_excluded_experiment)].copy()
    df_inst = df_inst[~df_inst.apply(lambda r: is_excluded_particle(str(r["exp_dir"]), r["particle"]), axis=1)].copy()
    df_inst["pid_key"] = df_inst["exp_dir"].astype(str) + "_" + df_inst["particle"].astype(str)

    df_dpi = pd.read_csv(DPI_CSV).set_index("bead_name")
    rng = np.random.default_rng(42)

    rows: List[Dict] = []
    for b in ORDER_BEADS:
        sub = df_inst[df_inst["bead_name"] == b]
        groups = [g for _, g in sub.groupby("pid_key")]
        n_g = len(groups)
        S_v, N_v, S_u, N_u = compute_per_cargo_pair_arrays(groups, M_MAX)
        Gv, Cv, msd_obs = eval_gk_msd(S_v, N_v)

        msd_zero = float(M_EVAL * Gv[0])
        msd_tot = float(msd_obs[M_EVAL - 1])
        msd_tail = msd_tot - msd_zero
        pe_eff_sq = msd_tail / msd_zero
        pe_eff = float(np.sqrt(max(0.0, pe_eff_sq)))

        tau_tail_int = integral_tau(Cv, start_k=1, max_k=INT_MAX_K)
        tau_v_slow = (tau_tail_int / float(Cv[1])) if (np.isfinite(Cv[1]) and Cv[1] > 0.05) else 0.0

        dkl = float(df_dpi.loc[b, "D_KL_obs"])
        dmt = float(df_dpi.loc[b, "D_MT_total"])
        eta_info = float(df_dpi.loc[b, "info_efficiency_D_KL_over_D_MT"])
        rc_xi = float(df_dpi.loc[b, "rc_over_xi"])
        diam = float(df_dpi.loc[b, "diameter_um"])

        pe_dt_sq = (4.0 / np.pi) * dkl
        pe_dt = float(np.sqrt(pe_dt_sq))
        amp_ratio = pe_eff / pe_dt if pe_dt > 0 else np.nan
        gain_inf = (2.0 * tau_v_slow / DT) if tau_v_slow > 0 else 0.0
        gain_fin = finite_time_ou_gain(M_EVAL, tau_v_slow, DT)

        # Particle-cluster bootstrap 95% CIs
        boot_pe_eff = np.full(N_BOOT, np.nan)
        boot_pe_eff_sq = np.full(N_BOOT, np.nan)
        boot_tau = np.full(N_BOOT, np.nan)
        boot_amp = np.full(N_BOOT, np.nan)
        for bi in range(N_BOOT):
            sel = rng.integers(0, n_g, size=n_g)
            b_gv, b_cv, b_msd = eval_gk_msd(S_v[sel], N_v[sel])
            b_zero = float(M_EVAL * b_gv[0])
            b_tail = float(b_msd[M_EVAL - 1]) - b_zero
            b_sq = b_tail / b_zero if b_zero > 0 else np.nan
            b_pe = float(np.sqrt(max(0.0, b_sq))) if np.isfinite(b_sq) else np.nan
            b_t_int = integral_tau(b_cv, start_k=1, max_k=INT_MAX_K)
            b_tau = (b_t_int / float(b_cv[1])) if (np.isfinite(b_cv[1]) and b_cv[1] > 0.05) else 0.0
            boot_pe_eff_sq[bi] = b_sq
            boot_pe_eff[bi] = b_pe
            boot_tau[bi] = b_tau
            boot_amp[bi] = b_pe / pe_dt if (pe_dt > 0 and np.isfinite(b_pe)) else np.nan

        rows.append({
            "bead_name": b,
            "diameter_um": diam,
            "diam_label": f"{fmt_diam(diam)} µm",
            "rc_over_xi": rc_xi,
            "n_cargos": n_g,
            "D_KL": dkl,
            "D_MT": dmt,
            "eta_info": eta_info,
            "Cv_4s": float(Cv[1]),
            "MSD_zero_240s": msd_zero,
            "MSD_tail_240s": msd_tail,
            "MSD_tot_240s": msd_tot,
            "Pe_dt": pe_dt,
            "Pe_dt_sq": pe_dt_sq,
            "Pe_eff": pe_eff,
            "Pe_eff_ci_lo": float(np.nanpercentile(boot_pe_eff, 2.5)),
            "Pe_eff_ci_hi": float(np.nanpercentile(boot_pe_eff, 97.5)),
            "Pe_eff_sq": pe_eff_sq,
            "Pe_eff_sq_ci_lo": float(np.nanpercentile(boot_pe_eff_sq, 2.5)),
            "Pe_eff_sq_ci_hi": float(np.nanpercentile(boot_pe_eff_sq, 97.5)),
            "tau_v_slow_s": float(tau_v_slow),
            "tau_v_slow_ci_lo": float(np.nanpercentile(boot_tau, 2.5)),
            "tau_v_slow_ci_hi": float(np.nanpercentile(boot_tau, 97.5)),
            "amp_ratio": float(amp_ratio),
            "amp_ratio_ci_lo": float(np.nanpercentile(boot_amp, 2.5)),
            "amp_ratio_ci_hi": float(np.nanpercentile(boot_amp, 97.5)),
            "gain_inf_2tau_over_dt": float(gain_inf),
            "sqrt_gain_inf": float(np.sqrt(max(0.0, gain_inf))),
            "gain_finite_240s": float(gain_fin),
            "sqrt_gain_finite": float(np.sqrt(max(0.0, gain_fin))),
            "Pe_eff_sq_hom": pe_dt_sq * gain_fin,
            "Pe_eff_sq_2state": np.sqrt(max(0.0, dkl)) * gain_fin,
            "Pe_eff_sq_ou": max(0.0, float(Cv[1])) * gain_fin,
        })

    return pd.DataFrame(rows)


def make_figure(df: pd.DataFrame) -> None:
    """Render the 3-panel Péclet-relaxation verification figure."""
    setup_matplotlib()
    plt.rcParams.update({
        "figure.constrained_layout.use": False,
        "font.size": 9.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.8,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.35), dpi=300)
    plt.subplots_adjust(left=0.055, right=0.985, top=0.87, bottom=0.15, wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (a): Local Pe_dt vs Macroscopic Pe_eff against x = R_c / xi
    # ------------------------------------------------------------------
    ax = axes[0]
    x_vals = df["rc_over_xi"].values
    pe_eff = df["Pe_eff"].values
    pe_dt = df["Pe_dt"].values
    yerr_lo = np.maximum(0.0, pe_eff - df["Pe_eff_ci_lo"].values)
    yerr_hi = np.maximum(0.0, df["Pe_eff_ci_hi"].values - pe_eff)

    ax.axhspan(1.0, 20.0, color="#ECFDF5", alpha=0.55, zorder=0)
    ax.axhspan(0.02, 1.0, color="#F8FAFC", alpha=0.85, zorder=0)
    ax.axhline(1.0, color="#475569", ls="--", lw=1.1, zorder=1)

    ax.errorbar(
        x_vals, pe_eff, yerr=[yerr_lo, yerr_hi],
        fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.5, alpha=0.65, zorder=2,
    )
    ax.plot(x_vals, pe_eff, "-", color="#0F172A", lw=1.6, zorder=3,
            label=r"Macroscopic $\mathrm{Pe}_{\mathrm{eff}} = \sqrt{\mathrm{MSD}_{\mathrm{tail}}/\mathrm{MSD}_{\mathrm{zero}}}$")
    ax.plot(x_vals, pe_dt, "--s", color="#64748B", ms=5.0, mfc="white", mew=1.2, lw=1.2, zorder=3,
            label=r"Local 1-step $\mathrm{Pe}_{\Delta t} = \sqrt{(4/\pi)\,D_{\mathrm{KL}}}$")

    for _, r in df.iterrows():
        c, m = BEAD_STYLE[r["bead_name"]]
        ax.scatter(r["rc_over_xi"], r["Pe_eff"], s=58, color=c, marker=m,
                   edgecolor="white", linewidth=0.7, zorder=4)

    # Annotate bead sizes near Pe_eff curve without overlap
    label_offsets_a = {
        "beads06um": (7, 6, "left"),
        "beads1um":  (8, 6, "left"),
        "beads3um":  (-7, 10, "right"),
        "beads7um":  (-3, 11, "center"),
        "beads5um":  (7, 8, "left"),
        "beads20um": (-8, -8, "right"),
    }
    for _, r in df.iterrows():
        dx, dy, ha = label_offsets_a[r["bead_name"]]
        ax.annotate(
            r["diam_label"],
            xy=(r["rc_over_xi"], r["Pe_eff"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, color="#1E293B", ha=ha, va="center",
        )

    # Highlight ~9x persistence amplification at smallest bead
    x0, y0_dt, y0_eff = x_vals[0], pe_dt[0], pe_eff[0]
    ax.annotate(
        "", xy=(x0 * 0.85, y0_eff * 0.92), xytext=(x0 * 0.85, y0_dt * 1.12),
        arrowprops=dict(arrowstyle="<->", color="#882255", lw=1.2),
    )
    ax.text(x0 * 0.78, np.sqrt(y0_dt * y0_eff), f"×{y0_eff / y0_dt:.1f}",
            fontsize=8.2, fontweight="bold", color="#882255", ha="right", va="center")

    ax.text(0.97, 0.95, r"Advection-dominated ($\mathrm{Pe} > 1$)", transform=ax.transAxes,
            fontsize=7.5, color="#065F46", ha="right", va="top")
    ax.text(0.16, 0.85, r"Diffusion-dominated ($\mathrm{Pe} < 1$)",
            fontsize=7.5, color="#475569", ha="left", va="top")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.04, 3.2)
    ax.set_ylim(0.035, 11.0)
    ax.set_xlabel(r"Dimensionless cargo radius $x = R_c / \xi$")
    ax.set_ylabel(r"Péclet number $\mathrm{Pe}$")
    ax.set_title("Local vs. macroscopic Péclet number")
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92)
    ax.text(-0.14, 1.07, "(a)", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel (b): Amplification Pe_eff / Pe_dt vs sqrt(2 tau_v^slow / dt)
    # ------------------------------------------------------------------
    ax = axes[1]
    pos = df[df["tau_v_slow_s"] > 0].copy()
    x_amp = pos["sqrt_gain_inf"].values
    y_amp = pos["amp_ratio"].values
    yerr_lo_b = np.maximum(0.0, y_amp - pos["amp_ratio_ci_lo"].values)
    yerr_hi_b = np.maximum(0.0, pos["amp_ratio_ci_hi"].values - y_amp)

    # Reference lines: infinite-time y=x and finite-time sqrt(g(60, tau))
    tau_grid = np.logspace(np.log10(2.0), np.log10(260.0), 200)
    x_grid = np.sqrt(2.0 * tau_grid / DT)
    y_fin_grid = np.array([np.sqrt(finite_time_ou_gain(M_EVAL, t, DT)) for t in tau_grid])
    ax.plot(x_grid, x_grid, "--", color="#64748B", lw=1.1, label=r"Infinite-time: $y = \sqrt{2\tau_p/\Delta t}$", zorder=1)
    ax.plot(x_grid, y_fin_grid, ":", color="#0F172A", lw=1.3, label=r"Finite-time ($240\,\mathrm{s}$): $\sqrt{g(M,\tau_p)}$", zorder=1)

    # Power-law fit on 5 positive sizes
    lx, ly = np.log10(x_amp), np.log10(y_amp)
    slope_b, intercept_b, r_val_b, p_val_b, _ = stats.linregress(lx, ly)
    rho_b, p_rho_b = stats.spearmanr(x_amp, y_amp)
    x_fit = np.logspace(np.log10(x_amp.min() * 0.85), np.log10(x_amp.max() * 1.1), 100)
    ax.plot(x_fit, 10 ** (intercept_b + slope_b * np.log10(x_fit)), "-", color="#882255", lw=1.3, alpha=0.8,
            label=rf"Fit (slope={slope_b:.2f}, $R^2_{{\log}}={r_val_b**2:.2f}$)", zorder=2)

    ax.errorbar(
        x_amp, y_amp, yerr=[yerr_lo_b, yerr_hi_b],
        fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.5, alpha=0.65, zorder=3,
    )
    for _, r in pos.iterrows():
        c, m = BEAD_STYLE[r["bead_name"]]
        ax.scatter(r["sqrt_gain_inf"], r["amp_ratio"], s=60, color=c, marker=m,
                   edgecolor="white", linewidth=0.7, zorder=4)

    label_offsets_b = {
        "beads06um": (-7, 10, "right"),
        "beads1um":  (8, -10, "left"),
        "beads3um":  (8, -8, "left"),
        "beads7um":  (8, 8, "left"),
        "beads5um":  (8, 2, "left"),
    }
    for _, r in pos.iterrows():
        dx, dy, ha = label_offsets_b[r["bead_name"]]
        ax.annotate(
            r["diam_label"],
            xy=(r["sqrt_gain_inf"], r["amp_ratio"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6, color="#1E293B", ha=ha, va="center",
        )

    # 20 um caging point (tau < 4 s -> plotted at upper bound tau = 2 s => x=1)
    r20 = df[df["bead_name"] == "beads20um"].iloc[0]
    c20, m20 = BEAD_STYLE["beads20um"]
    x20_bound = 1.0  # sqrt(2 * 2s / 4s) = 1.0 (representing tau < 4 s)
    y20 = r20["amp_ratio"]
    ax.scatter(x20_bound, y20, s=60, facecolor="white", edgecolor=c20, marker=m20, linewidth=1.6, zorder=4)
    ax.annotate(
        "", xy=(x20_bound * 0.72, y20), xytext=(x20_bound * 0.96, y20),
        arrowprops=dict(arrowstyle="->", color=c20, lw=1.3),
    )
    ax.text(x20_bound * 1.08, y20, "20 µm\n" + r"($\tau_{\mathbf{v}}^{\mathrm{slow}} < 4\,\mathrm{s}$)",
            fontsize=7.4, color="#334155", ha="left", va="center")

    ax.text(
        0.04, 0.96,
        f"Spearman $\\rho = {rho_b:+.2f}$ ($p = {p_rho_b:.3f}$)",
        transform=ax.transAxes, fontsize=7.8, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#E2E8F0", alpha=0.9),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.65, 13.5)
    ax.set_ylim(0.8, 35.0)
    ax.set_xlabel(r"Persistence factor $\sqrt{2\,\tau_{\mathbf{v}}^{\mathrm{slow}} / \Delta t}$")
    ax.set_ylabel(r"Péclet amplification $\mathrm{Pe}_{\mathrm{eff}} / \mathrm{Pe}_{\Delta t}$")
    ax.set_title(r"Amplification by cargo relaxation time $\tau_{\mathbf{v}}^{\mathrm{slow}}$")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.92)
    ax.text(-0.14, 1.07, "(b)", transform=ax.transAxes, fontsize=11, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel (c): Parity plot Observed vs Predicted Pe_eff^2
    # ------------------------------------------------------------------
    ax = axes[2]
    y_obs = pos["Pe_eff_sq"].values
    p_hom = pos["Pe_eff_sq_hom"].values
    p_2st = pos["Pe_eff_sq_2state"].values
    p_ou = pos["Pe_eff_sq_ou"].values

    r2_hom, rmse_hom = r2_log10(y_obs, p_hom)
    r2_2st, rmse_2st = r2_log10(y_obs, p_2st)
    r2_ou, rmse_ou = r2_log10(y_obs, p_ou)

    grid_c = np.logspace(-1.1, 1.75, 100)
    ax.fill_between(grid_c, grid_c / 2.0, grid_c * 2.0, color="#F1F5F9", alpha=0.9, label=r"$\times 2$ factor band", zorder=0)
    ax.plot(grid_c, grid_c, "--", color="#334155", lw=1.2, label=r"Identity ($y=x$)", zorder=1)

    ax.scatter(p_hom, y_obs, s=54, marker="o", facecolor="white", edgecolor="#64748B", linewidth=1.4, zorder=3,
               label=rf"Homog. drift $\mathrm{{Pe}}_{{\Delta t}}^2 g$: $R^2={r2_hom:.2f}$, RMSE={rmse_hom:.2f}")
    ax.scatter(p_2st, y_obs, s=60, marker="^", color="#882255", edgecolor="white", linewidth=0.6, zorder=4,
               label=rf"2-state $\sqrt{{D_{{\mathrm{{KL}}}}}}\,g$: $R^2={r2_2st:.2f}$, RMSE={rmse_2st:.2f}")
    ax.scatter(p_ou, y_obs, s=54, marker="s", color="#117733", edgecolor="white", linewidth=0.6, zorder=4,
               label=rf"OU baseline $C_{{\mathbf{{v}}}}(4\mathrm{{s}})\,g$: $R^2={r2_ou:.2f}$, RMSE={rmse_ou:.2f}")

    # Connect horizontal shifts for clarity & label sizes near 2-state points
    for _, r in pos.iterrows():
        ax.plot([r["Pe_eff_sq_hom"], r["Pe_eff_sq_ou"]], [r["Pe_eff_sq"], r["Pe_eff_sq"]],
                "-", color="#CBD5E1", lw=0.8, zorder=2)

    label_offsets_c = {
        "beads06um": (-7, 7, "right"),
        "beads1um":  (-7, 6, "right"),
        "beads3um":  (0, 10, "center"),
        "beads7um":  (0, -13, "center"),
        "beads5um":  (0, 9, "center"),
    }
    for _, r in pos.iterrows():
        dx, dy, ha = label_offsets_c[r["bead_name"]]
        ax.annotate(
            r["diam_label"],
            xy=(r["Pe_eff_sq_2state"], r["Pe_eff_sq"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.4, color="#882255", ha=ha, va="center",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.08, 45.0)
    ax.set_ylim(0.75, 42.0)
    ax.set_xlabel(r"Predicted $\mathrm{Pe}_{\mathrm{eff}}^2 = A \cdot g(M,\tau_{\mathbf{v}}^{\mathrm{slow}})$")
    ax.set_ylabel(r"Observed $\mathrm{Pe}_{\mathrm{eff}}^2 = \mathrm{MSD}_{\mathrm{tail}}/\mathrm{MSD}_{\mathrm{zero}}$")
    ax.set_title(r"Predicting $\mathrm{Pe}_{\mathrm{eff}}^2$ from $D_{\mathrm{KL}}$ and $\tau_{\mathbf{v}}^{\mathrm{slow}}$")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.93, fontsize=7.0)
    ax.text(-0.14, 1.07, "(c)", transform=ax.transAxes, fontsize=11, fontweight="bold")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "peclet_relaxation_verification.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "peclet_relaxation_verification.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    df = compute_metrics()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "peclet_relaxation_summary.csv"
    df.to_csv(csv_path, index=False)

    cols = [
        "bead_name", "diameter_um", "rc_over_xi", "D_KL", "eta_info",
        "Pe_dt", "Pe_eff", "tau_v_slow_s", "amp_ratio", "sqrt_gain_inf", "sqrt_gain_finite",
        "Pe_eff_sq", "Pe_eff_sq_hom", "Pe_eff_sq_2state", "Pe_eff_sq_ou",
    ]
    print("=== Péclet & Relaxation Summary ===")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    pos = df[df["tau_v_slow_s"] > 0]
    for name, col in [
        ("Homogeneous drift (Pe_dt^2 * g)", "Pe_eff_sq_hom"),
        ("2-state Run/Stall (sqrt(D_KL) * g)", "Pe_eff_sq_2state"),
        ("OU baseline (Cv(4s) * g)", "Pe_eff_sq_ou"),
    ]:
        r2, rmse = r2_log10(pos["Pe_eff_sq"].values, pos[col].values)
        print(f"{name:38s}: R^2_log10 = {r2:.4f}, RMSE_log10 = {rmse:.4f}")

    rho, p_rho = stats.spearmanr(pos["sqrt_gain_inf"].values, pos["amp_ratio"].values)
    slope, intercept, r_val, p_val, _ = stats.linregress(
        np.log10(pos["sqrt_gain_inf"].values), np.log10(pos["amp_ratio"].values)
    )
    print(f"Panel (b) amplification correlation   : Spearman rho={rho:+.4f} (p={p_rho:.4g}), slope={slope:.4f}, R^2_log10={r_val**2:.4f}")

    make_figure(df)
    print(f"Saved: {OUT_DIR / 'peclet_relaxation_verification.png'}")
    print(f"Saved: {OUT_DIR / 'peclet_relaxation_verification.svg'}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
