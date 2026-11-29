from pathlib import Path
import numpy as np
import pandas as pd
from style import COLOR_CARGO

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_CANDIDATES = [
    ROOT / "figure" / "per_point_v_dot_u" / "data_processing_inequality_summary.csv",
    ROOT / "figure" / "data_processing_inequality_summary.csv",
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


def source_data(yscale="linear"):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)


def draw(fig, yscale="linear"):
    """Draw model-free information transfer efficiency eta = D_KL / D_MT vs Rc / xi."""
    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\ndata_processing_inequality_summary.csv",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)
    x = df["rc_over_xi"].to_numpy(dtype=float)
    y = df["info_efficiency_D_KL_over_D_MT"].to_numpy(dtype=float)

    col_eta = COLOR_CARGO
    edge_col = "white" if is_dark() else "black"
    ref_col = "#bbbbbb" if is_dark() else "#555555"

    ax.axvline(1.0, color=ref_col, linestyle="-.", alpha=0.7, zorder=1, label=r"$R_c / \xi = 1$")

    xerr_val = df["rc_over_xi_sem"].to_numpy(dtype=float) if "rc_over_xi_sem" in df.columns else None
    yerr_eta = None
    if "eta_info_ci_low" in df.columns and "eta_info_ci_high" in df.columns:
        y_lo = np.clip(df["eta_info_ci_low"].to_numpy(dtype=float), 1e-4 if yscale == "log" else 0.0, None)
        y_hi = df["eta_info_ci_high"].to_numpy(dtype=float)
        yerr_eta = [np.maximum(0.0, y - y_lo), np.maximum(0.0, y_hi - y)]

    ax.errorbar(
        x, y, yerr=yerr_eta, xerr=xerr_val, fmt="s-", markersize=4.2,
        color=col_eta, markeredgecolor=edge_col, capsize=3.0,
        label=r"$\eta = D_{\mathrm{KL}} / D_{\mathrm{MT}}$ (95% CI)", zorder=4,
    )

    if yscale == "log":
        annot_off = {
            0.63: (6, 5, "left"),
            1.18: (6, 4, "left"),
            3.37: (-6, -11, "right"),
            7.24: (-6, -11, "right"),
            5.00: (-6, -11, "right"),
            20.0: (-6, -12, "right"),
        }
        ax.set_yscale("log")
        ax.set_ylim(2e-3, 0.35)
    else:
        annot_off = {
            0.63: (6, 4, "left"),
            1.18: (6, 4, "left"),
            3.37: (6, 4, "left"),
            7.24: (-6, -10, "right"),
            5.00: (0, 18, "center"),
            20.0: (-6, 6, "right"),
        }
        ax.set_ylim(0.0, 0.20)

    for _, r in df.iterrows():
        ox, oy, ha_s = annot_off.get(round(float(r["diameter_um"]), 2), (5, 4, "left"))
        ax.annotate(
            f"{_fmt_diam(r['diameter_um'])} µm",
            xy=(r["rc_over_xi"], r["info_efficiency_D_KL_over_D_MT"]),
            xytext=(ox, oy), textcoords="offset points", ha=ha_s, color=col_eta,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.045, 3.3)
    ax.set_xlabel(r"Dimensionless Cargo Radius $R_c / \xi$")
    ax.set_ylabel(r"Information Transfer Efficiency $\eta = D_{\mathrm{KL}} / D_{\mathrm{MT}}$")
    ax.legend(loc="upper center", framealpha=0.88, markerscale=0.85, handlelength=1.4)
