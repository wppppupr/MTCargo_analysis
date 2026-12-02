"""1-category beeswarm plot of background MT correlation length xi across cargo sizes."""

from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from style import get_bead_style

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False


ROOT = Path(__file__).resolve().parent.parent.parent
EXP_CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_length_per_experiment.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_length_per_experiment.csv"),
    ROOT / "figure" / "bg_angular_correlation" / "bg_angular_correlation_length_per_experiment.csv",
    ROOT / "figure" / "bg_angular_correlation_length_per_experiment.csv",
    ROOT / "bg_angular_correlation_length_per_experiment.csv",
]
SUMMARY_CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_length_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_length_summary.csv"),
    ROOT / "figure" / "bg_angular_correlation" / "bg_angular_correlation_length_summary.csv",
    ROOT / "figure" / "bg_angular_correlation_length_summary.csv",
    ROOT / "bg_angular_correlation_length_summary.csv",
]


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def _beeswarm_offsets(
    y_vals: np.ndarray,
    sort_tiebreak: np.ndarray,
    dx_min: float = 0.095,
    dy_min: float = 0.62,
    max_spread: float = 0.34,
    step: float = 0.005,
) -> np.ndarray:
    """Compute deterministic non-overlapping horizontal offsets around 0 for 1D points."""
    n = len(y_vals)
    offsets = np.zeros(n, dtype=float)
    order = np.lexsort((sort_tiebreak, y_vals))
    placed: list[tuple[float, float]] = []

    candidates = [0.0]
    k = 1
    while k * step <= max_spread + 1e-9:
        candidates.append(k * step)
        candidates.append(-k * step)
        k += 1

    for idx in order:
        yi = float(y_vals[idx])
        chosen = 0.0
        best_cost = np.inf
        for cand in candidates:
            ok = True
            min_clear = np.inf
            for px, py in placed:
                d2 = ((cand - px) / dx_min) ** 2 + ((yi - py) / dy_min) ** 2
                if d2 < 1.0:
                    ok = False
                    if d2 < min_clear:
                        min_clear = d2
            if ok:
                chosen = cand
                break
            if -min_clear < best_cost:
                best_cost = -min_clear
                chosen = cand
        offsets[idx] = chosen
        placed.append((chosen, yi))

    return offsets


def _load_beads_data():
    exp_path = next((p for p in EXP_CSV_CANDIDATES if p.exists()), None)
    if exp_path is not None:
        df = pd.read_csv(exp_path)
        df = df[df["bead_name"] != "control"].copy()
        df = df[np.isfinite(df["diameter_um"]) & np.isfinite(df["xi_um"])].copy()
        sort_cols = ["diameter_um", "exp_dir"] if "exp_dir" in df.columns else ["diameter_um"]
        return df.sort_values(sort_cols).reset_index(drop=True), "xi_um"

    summary_path = next((p for p in SUMMARY_CSV_CANDIDATES if p.exists()), None)
    if summary_path is not None:
        df = pd.read_csv(summary_path)
        df = df[df["bead_name"] != "control"].copy()
        df = df[np.isfinite(df["diameter_um"]) & np.isfinite(df["xi_bg_mean_um"])].copy()
        return df.sort_values("diameter_um").reset_index(drop=True), "xi_bg_mean_um"

    return pd.DataFrame(), None


def source_data():
    df, _ = _load_beads_data()
    return df


def draw(fig, show_legend: bool = False):
    """Draw 1-category beeswarm plot of background MT correlation length xi across all bead experiments."""
    ax = fig.add_subplot(111)
    df, y_col = _load_beads_data()
    if y_col is None or df.empty:
        ax.text(
            0.5, 0.5,
            "Missing:\nbg_angular_correlation_length_per_experiment.csv",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    dark = is_dark()
    if dark:
        fill_col, fill_alpha, stroke_col, text_col = "#34D399", 0.25, "#6EE7B7", "#6EE7B7"
        edge_col, bg_col = "white", "black"
    else:
        fill_col, fill_alpha, stroke_col, text_col = "#A7F3D0", 0.50, "#10B981", "#059669"
        edge_col, bg_col = "#222222", "white"

    ax.axhline(0.0, color="#888888", linestyle="-", alpha=0.35, zorder=0)

    vals = df[y_col].to_numpy(dtype=float)
    diams = df["diameter_um"].to_numpy(dtype=float)
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    cat_x = 0.0
    ax.boxplot(
        [vals],
        positions=[cat_x],
        widths=0.64,
        whis=(0, 100),
        showfliers=False,
        patch_artist=True,
        manage_ticks=False,
        boxprops=dict(
            facecolor=to_rgba(fill_col, fill_alpha),
            edgecolor=to_rgba(stroke_col, 0.85),
            zorder=2,
        ),
        whiskerprops=dict(color=stroke_col, alpha=0.85, zorder=2),
        capprops=dict(color=stroke_col, alpha=0.85, zorder=2),
        medianprops=dict(color=stroke_col, zorder=5),
    )

    x_offs = _beeswarm_offsets(vals, diams)
    for i, row in df.iterrows():
        bname = str(row["bead_name"]) if "bead_name" in df.columns else None
        color, marker = get_bead_style(d_um=row["diameter_um"], bead_name=bname)
        ax.plot(
            cat_x + float(x_offs[i]),
            float(vals[i]),
            linestyle="none",
            marker=marker,
            markersize=4.2,
            markerfacecolor=color,
            markeredgecolor=edge_col,
            alpha=0.92,
            zorder=4,
        )

    ax.text(
        cat_x, 7.85,
        rf"${mean:.2f} \pm {sd:.2f}\,\mu\mathrm{{m}}$",
        ha="center", va="center", color=text_col, zorder=5,
    )

    if show_legend:
        bead_entries = (
            df[["bead_name", "diameter_um"]]
            .drop_duplicates()
            .sort_values("diameter_um")
        )
        handles = []
        for _, r in bead_entries.iterrows():
            bname = str(r["bead_name"])
            d_um = float(r["diameter_um"])
            color, marker = get_bead_style(d_um=d_um, bead_name=bname)
            handles.append(
                Line2D(
                    [0], [0],
                    linestyle="none",
                    marker=marker,
                    markersize=4.5,
                    markerfacecolor=color,
                    markeredgecolor=edge_col,
                    label=rf"{_fmt_diam(d_um)} $\mu$m",
                )
            )
        ax.legend(
            handles=handles,
            loc="lower left",
            ncol=2,
            framealpha=0.88,
            markerscale=0.85,
            handlelength=1.0,
            handletextpad=0.35,
            columnspacing=0.7,
            facecolor=bg_col,
        )

    ax.set_xticks([cat_x])
    ax.set_xticklabels(["Background"])
    for tick_label in ax.get_xticklabels():
        tick_label.set_color(text_col)
    ax.set_xlim(-0.62, 0.62)
    ax.set_ylim(-0.3, 8.8)
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_ylabel(r"Correlation Length $\xi$ [$\mu\mathrm{m}$]")
