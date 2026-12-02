from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from style import get_bead_style

try:
    from fignimble import is_dark
except ImportError:
    is_dark = lambda: False

ROOT = Path(__file__).resolve().parent.parent.parent
U_CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/per_point_cos_effective_potential_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "per_point_cos_effective_potential_summary.csv",
    ROOT / "figure" / "per_point_cos_effective_potential_summary.csv",
]
GVM_CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/gvm_moments_and_potential_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "gvm_moments_and_potential_summary.csv",
    ROOT / "figure" / "gvm_moments_and_potential_summary.csv",
]


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def draw_bead_potential(fig, bead_name: str):
    """Draw observed effective potential U_eff(c) + GvM theory curve for one cargo size."""
    ax = fig.add_subplot(111)
    u_path = next((p for p in U_CSV_CANDIDATES if p.exists()), None)
    gvm_path = next((p for p in GVM_CSV_CANDIDATES if p.exists()), None)
    if u_path is None or gvm_path is None:
        ax.text(0.5, 0.5, "Missing summary CSVs", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    df_u = pd.read_csv(u_path)
    df_g = pd.read_csv(gvm_path)
    sub = df_u[df_u["bead_name"] == bead_name].sort_values("c_center")
    g_row = df_g[df_g["bead_name"] == bead_name]
    if sub.empty or g_row.empty:
        ax.text(0.5, 0.5, f"No data for {bead_name}", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    d_um = float(sub["diameter_um"].iloc[0])
    rc_xi = float(g_row["rc_over_xi"].iloc[0])
    k1 = float(g_row["kappa_1_gvm"].iloc[0])
    k2 = float(g_row["kappa_2_gvm"].iloc[0])
    color, marker = get_bead_style(d_um=d_um, bead_name=bead_name)

    x = sub["c_center"].to_numpy(dtype=float)
    u = sub["u_eff"].to_numpy(dtype=float)
    valid = np.isfinite(u)

    edge_col = "white" if is_dark() else "#222222"
    bg_col = "black" if is_dark() else "white"

    ax.axhline(0.0, color="#666666", linestyle="--", alpha=0.6, zorder=1)
    ax.axvline(0.0, color="#888888", linestyle=":", alpha=0.5, zorder=1)

    if "u_eff_ci_low" in sub.columns and "u_eff_ci_high" in sub.columns:
        u_lo = sub["u_eff_ci_low"].to_numpy(dtype=float)
        u_hi = sub["u_eff_ci_high"].to_numpy(dtype=float)
        v_ci = valid & np.isfinite(u_lo) & np.isfinite(u_hi)
        ax.fill_between(x[v_ci], u_lo[v_ci], u_hi[v_ci], color=color, alpha=0.18, edgecolor="none", zorder=2)

    ax.plot(x[valid], u[valid], marker=marker, linestyle="-", markersize=3.0, color=color, zorder=4)

    c_grid = np.linspace(-1.0, 1.0, 200)
    u_gvm_at_x = -k1 * x[valid] - k2 * (2.0 * x[valid]**2 - 1.0)
    offset = float(np.mean(u[valid] - u_gvm_at_x))
    u_gvm = -k1 * c_grid - k2 * (2.0 * c_grid**2 - 1.0) + offset
    ax.plot(c_grid, u_gvm, linestyle="--", color=edge_col, zorder=5)

    badge_handle = Line2D(
        [0], [0],
        marker=marker, linestyle="none", markersize=4.8,
        markerfacecolor=color, markeredgecolor=edge_col,
        label=rf"{_fmt_diam(d_um)} $\mu$m",
    )
    ax.legend(
        handles=[badge_handle],
        loc="lower left",
        frameon=True,
        facecolor=bg_col,
        edgecolor=color,
        framealpha=0.90,
        handlelength=1.0,
        handletextpad=0.45,
        borderpad=0.35,
    )

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.5, 1.0)
    ax.set_xlabel(r"$c = \cos\theta_i$")
    ax.set_ylabel(r"$\widetilde{U}_{\mathrm{eff}}(c)$")
    #ax.grid(True, linestyle="--", alpha=0.35)
