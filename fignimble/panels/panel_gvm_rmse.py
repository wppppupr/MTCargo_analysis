from pathlib import Path
import numpy as np
import pandas as pd
from style import get_bead_style

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/gvm_moments_and_potential_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "gvm_moments_and_potential_summary.csv",
    ROOT / "figure" / "gvm_moments_and_potential_summary.csv",
    ROOT / "gvm_moments_and_potential_summary.csv",
]


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def draw(fig):
    """Draw zero-fitting GvM potential residual (RMSE) vs 2R_c / xi."""
    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(0.5, 0.5, "Missing:\ngvm_moments_and_potential_summary.csv\nRun analysis/calc_gvm_potential.py",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    df_out = pd.read_csv(csv_path).sort_values("rc_over_xi")
    ax.plot(2.0 * df_out["rc_over_xi"], df_out["rmse_U_obs_vs_GvM"], "-", color="#444444", alpha=0.65, zorder=2)

    offsets = {
        "beads06um": (8, 6, "left", "bottom"),
        "beads1um":  (-8, -10, "right", "top"),
        "beads3um":  (7, 10, "left", "bottom"),
        "beads7um":  (-6, -12, "right", "top"),
        "beads5um":  (8, 12, "left", "bottom"),
        "beads20um": (0, -12, "center", "top"),
    }

    for _, r in df_out.iterrows():
        bname = r["bead_name"]
        color, marker = get_bead_style(bead_name=bname)
        xv = 2.0 * float(r["rc_over_xi"])
        xerr_v = 2.0 * float(r["rc_over_xi_sem"])
        yv = float(r["rmse_U_obs_vs_GvM"])
        yerr = [[max(0.0, yv - float(r["rmse_ci_low"]))], [max(0.0, float(r["rmse_ci_high"]) - yv)]]
        ax.errorbar(xv, yv, yerr=yerr, xerr=xerr_v,
                    fmt=marker, color=color, markersize=4.5, markeredgecolor="#222222",
                    ecolor=color, capsize=3.0, zorder=4)
        dx, dy, ha, va = offsets.get(bname, (6, 4, "left", "center"))
        ax.annotate(
            rf"{_fmt_diam(r['diameter_um'])} $\mu$m",
            xy=(xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            color=color,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=3),
            zorder=5,
        )

    x_lock = 2.0 * 45.0 * np.pi / 512.0
    x_bulk = 2.0 * 45.0 * np.pi / 128.0
    ax.axvline(1.0, color="#d95f02", linestyle="--", alpha=0.85, label=r"$x_{\mathrm{lock}} \approx 0.55$")
    #ax.axvline(x_bulk, color="#222222", linestyle=":", alpha=0.85, label=r"$x_{\mathrm{bulk}} \approx 2.21$")
    #ax.axhline(0.0, color="#888888", linestyle="-")
    ax.set_xscale("log")
    ax.set_xlim(0.09, 7.2)
    ax.set_ylim(-0.03, 0.3)
    ax.set_xlabel(r"Dimensionless Cargo Diameter $2R_c / \xi$")
    ax.set_ylabel(r"$\mathrm{RMSE}$")
    #ax.grid(True, which="both", linestyle=":", alpha=0.55)
    #ax.legend(loc="upper right", framealpha=0.92)
