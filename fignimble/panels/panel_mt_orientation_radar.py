from pathlib import Path
import numpy as np
import pandas as pd
from style import get_bead_style

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/mt_orientation/mt_orientation_histogram.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/mt_orientation/mt_orientation_histogram.csv"),
    ROOT / "figure" / "mt_orientation" / "mt_orientation_histogram.csv",
]


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def _smooth_circular(y: np.ndarray, sigma_bins: float = 1.0) -> np.ndarray:
    """Periodic Gaussian smoothing for polar radar contour."""
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    if sigma_bins is None or float(sigma_bins) <= 0 or n < 3:
        return y.copy()
    k = int(np.ceil(3.0 * float(sigma_bins)))
    k = min(k, max(1, (n - 1) // 2))
    x = np.arange(-k, k + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (x / float(sigma_bins)) ** 2)
    ker /= ker.sum()
    y_pad = np.concatenate([y[-k:], y, y[:k]])
    return np.convolve(y_pad, ker, mode="same")[k:k + n]


def source_data():
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path)


def draw(fig, smooth_sigma_bins: float = 1.0, show_legend: bool = False):
    """Draw MT flow orientation radar chart relative to the nematic axis."""
    ax = fig.add_subplot(111, projection="polar")
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(0.5, 0.5, "Missing:\nmt_orientation_histogram.csv",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path)
    if "weighting" in df.columns and (df["weighting"] == "none").any():
        df = df[df["weighting"] == "none"]

    uniform = 1.0 / (2.0 * np.pi)
    th_circ = np.linspace(0.0, 2.0 * np.pi, 361)
    ax.plot(th_circ, np.full_like(th_circ, uniform), color="#888888", ls=":",
            zorder=2, label=r"Uniform $1/2\pi$")

    for d_um, sub in df.groupby("diameter_um", sort=True):
        theta = np.mod(sub["angle_center_rad"].to_numpy(dtype=float), 2.0 * np.pi)
        order = np.argsort(theta)
        theta_sorted = theta[order]
        mean_sorted = sub["mean_density"].to_numpy(dtype=float)[order]
        sm = _smooth_circular(mean_sorted, smooth_sigma_bins)

        th_closed = np.concatenate([theta_sorted, [theta_sorted[0] + 2.0 * np.pi]])
        sm_closed = np.concatenate([sm, [sm[0]]])

        bname = str(sub["bead_name"].iloc[0]) if "bead_name" in sub.columns else None
        color, _ = get_bead_style(d_um=d_um, bead_name=bname)
        ax.plot(th_closed, sm_closed, color=color, label=rf"{_fmt_diam(d_um)} $\mu$m", zorder=4)
        ax.fill(th_closed, np.clip(sm_closed, 0, None), color=color, alpha=0.12, edgecolor="none", zorder=3)

    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_xticks([0.0, np.pi / 2.0, np.pi, 3.0 * np.pi / 2.0])
    ax.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
    ax.grid(True, ls="--", alpha=0.45)

    if show_legend:
        ax.legend(loc="center left", bbox_to_anchor=(1.08, 0.5), framealpha=0.88, handlelength=1.4)
