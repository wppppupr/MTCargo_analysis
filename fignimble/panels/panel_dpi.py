from pathlib import Path
import numpy as np
import pandas as pd
from style import COLOR_CARGO, COLOR_MT

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_CANDIDATES = [
    ROOT / "figure" / "per_point_v_dot_u" / "data_processing_inequality_summary.csv",
    ROOT / "data_processing_inequality_summary.csv",
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/data_processing_inequality_summary.csv"),
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/data_processing_inequality_summary.csv"),
]


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def source_data():
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)


def draw(fig):
    """Draw model-free Data Processing Inequality hierarchy: D_KL <= D_MT."""
    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\ndata_processing_inequality_summary.csv\nRun analysis/calc_data_processing_inequality.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)
    x = df["rc_over_xi"].to_numpy(dtype=float)
    d_mt = df["D_MT_total"].to_numpy(dtype=float)
    d_kl = df["D_KL_obs"].to_numpy(dtype=float)

    col_dkl = COLOR_CARGO
    col_dmt = COLOR_MT
    edge_col = "white" if is_dark() else "black"
    ref_col = "#bbbbbb" if is_dark() else "#555555"

    ax.fill_between(
        x, d_mt, 10.0,
        color="#ffcccc", alpha=0.22, edgecolor="none",
        label=r"Forbidden ($D_{\mathrm{KL}} > D_{\mathrm{MT}}$)", zorder=1,
    )

    ax.errorbar(
        x, d_mt,
        yerr=df["D_MT_total_sem"].to_numpy(dtype=float) if "D_MT_total_sem" in df.columns else None,
        xerr=df["rc_over_xi_sem"].to_numpy(dtype=float) if "rc_over_xi_sem" in df.columns else None,
        fmt="o-", color=col_dmt, markersize=4.5, markeredgecolor=edge_col, capsize=3.0,
        label=r"$D_{\mathrm{MT}}$ (Virtual MT footprint)", zorder=4,
    )

    xerr_val = df["rc_over_xi_sem"].to_numpy(dtype=float) if "rc_over_xi_sem" in df.columns else None
    yerr_dkl = None
    if "D_KL_obs_ci_low" in df.columns and "D_KL_obs_ci_high" in df.columns:
        lo = np.maximum(1e-4, df["D_KL_obs_ci_low"].to_numpy(dtype=float))
        hi = df["D_KL_obs_ci_high"].to_numpy(dtype=float)
        yerr_dkl = [np.maximum(0.0, d_kl - lo), np.maximum(0.0, hi - d_kl)]

    ax.errorbar(
        x, d_kl, yerr=yerr_dkl, xerr=xerr_val, fmt="s-", color=col_dkl,
        markersize=4.5, markeredgecolor=edge_col, capsize=3.0,
        label=r"$D_{\mathrm{KL}}$ (Observed cargo, 95% CI)", zorder=5,
    )

    annot_off = {
        0.63: (-6, -10, "right"),
        1.18: (6, 5, "left"),
        3.37: (-6, -11, "right"),
        7.24: (6, 6, "left"),
        5.00: (6, 6, "left"),
        20.0: (-6, 6, "right"),
    }
    for _, r in df.iterrows():
        ox, oy, ha_s = annot_off.get(round(float(r["diameter_um"]), 2), (0, -11, "center"))
        ax.annotate(
            f"{_fmt_diam(r['diameter_um'])} µm",
            xy=(r["rc_over_xi"], r["D_KL_obs"]),
            xytext=(ox, oy), textcoords="offset points", ha=ha_s, color=col_dkl,
        )

    ax.axvline(1.0, color=ref_col, linestyle="-.", alpha=0.7, label=r"$R_c / \xi = 1$", zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.04, 3.3)
    ax.set_ylim(1e-3, 6.0)
    ax.set_xlabel(r"Dimensionless Cargo Radius $R_c / \xi$")
    ax.set_ylabel("KL Divergence [nats]")
    ax.legend(loc="lower left", framealpha=0.88, markerscale=0.85, handlelength=1.4)
