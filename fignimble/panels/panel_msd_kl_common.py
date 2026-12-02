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
CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/msd/msd_kl_relaxation_curves.csv"),
    ROOT / "figure" / "msd" / "msd_kl_relaxation_curves.csv",
]


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def draw_msd_kl(fig, bead_name: str, show_xlabel: bool = True, show_ylabel: bool = True):
    """Draw observed MSD(dt) markers vs zero-parameter theoretical MSD(dt) for one cargo size."""
    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(0.5, 0.5, "Missing:\nmsd_kl_relaxation_curves.csv\nRun analysis/calc_msd_from_kl_and_relaxation.py",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path)
    sub = df[df["bead_name"] == bead_name].sort_values("lag_s")
    if sub.empty:
        ax.text(0.5, 0.5, f"No data for {bead_name}", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    d_um = float(sub["diameter_um"].iloc[0])
    color, marker = get_bead_style(d_um=d_um, bead_name=bead_name)

    lags_s = sub["lag_s"].to_numpy(dtype=float)
    msd_obs = sub["msd_obs"].to_numpy(dtype=float)
    msd_ci_lo = sub["msd_ci_lo"].to_numpy(dtype=float)
    msd_ci_hi = sub["msd_ci_hi"].to_numpy(dtype=float)
    msd_kl = sub["msd_kl"].to_numpy(dtype=float)

    ax.fill_between(lags_s, np.clip(msd_ci_lo, 1e-4, None), msd_ci_hi,
                    color=color, alpha=0.18, edgecolor="none", zorder=2)
    ax.plot(lags_s, msd_obs, marker=marker, linestyle="none", markersize=3.0, color=color,
            label=f"Obs. {d_um:.2f} µm", zorder=5)
    ax.plot(lags_s, msd_kl, linestyle="-", color="white" if is_dark() else "#000000",
            label=r"$D_{\mathrm{KL}}+\tau_{\mathbf{v}}^{\mathrm{slow}}$", zorder=6)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(4.0, 320.0)
    ax.set_ylim(0.08, 1200.0)
    if show_xlabel:
        ax.set_xlabel(r"Lag time $\Delta t$ [s]")
    if show_ylabel:
        ax.set_ylabel(r"MSD [$\mu\mathrm{m}^2$]")

    edge_col = "white" if is_dark() else "#222222"
    bg_col = "black" if is_dark() else "white"
    badge_handle = Line2D(
        [0], [0],
        marker=marker, linestyle="none", markersize=4.8,
        markerfacecolor=color, markeredgecolor=edge_col,
        label=rf"{_fmt_diam(d_um)} $\mu$m",
    )
    ax.legend(
        handles=[badge_handle],
        loc="upper left",
        frameon=True,
        facecolor=bg_col,
        edgecolor=color,
        framealpha=0.90,
        handlelength=1.0,
        handletextpad=0.45,
        borderpad=0.35,
    )
    #ax.grid(True, which="both", linestyle="--", alpha=0.35)
