"""2-category beeswarm plot of global nematic and polar order parameters across cargo sizes."""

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
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/global_order/global_nematic_polar_order_experiments.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/global_order/global_nematic_polar_order_experiments.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/global_order/global_nematic_polar_order_experiments.csv"),
    ROOT / "figure" / "global_order" / "global_nematic_polar_order_experiments.csv",
    ROOT / "figure" / "global_nematic_polar_order_experiments.csv",
    ROOT / "global_nematic_polar_order_experiments.csv",
]
SUMMARY_CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/global_order/global_nematic_polar_order_summary.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/global_order/global_nematic_polar_order_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/global_order/global_nematic_polar_order_summary.csv"),
    ROOT / "figure" / "global_order" / "global_nematic_polar_order_summary.csv",
    ROOT / "figure" / "global_nematic_polar_order_summary.csv",
    ROOT / "global_nematic_polar_order_summary.csv",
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
    dx_min: float = 0.068,
    dy_min: float = 0.056,
    max_spread: float = 0.30,
    step: float = 0.004,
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


def source_data():
    exp_path = next((p for p in EXP_CSV_CANDIDATES if p.exists()), None)
    if exp_path is None:
        return pd.DataFrame()
    return pd.read_csv(exp_path).sort_values("diameter_um").reset_index(drop=True)


def draw(fig):
    """Draw 2-category beeswarm plot of global nematic and polar order across all experiments."""
    ax = fig.add_subplot(111)
    exp_path = next((p for p in EXP_CSV_CANDIDATES if p.exists()), None)
    summary_path = next((p for p in SUMMARY_CSV_CANDIDATES if p.exists()), None)

    if exp_path is None and summary_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\nglobal_nematic_polar_order_experiments.csv",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    if exp_path is not None:
        df = pd.read_csv(exp_path).sort_values(["diameter_um", "exp_name"]).reset_index(drop=True)
        nem_col, pol_col = "nematic_order", "polar_order"
    else:
        df = pd.read_csv(summary_path).sort_values("diameter_um").reset_index(drop=True)
        nem_col, pol_col = "nematic_mean", "polar_mean"

    dark = is_dark()
    edge_col = "white" if dark else "#222222"
    ref_col = "#bbbbbb" if dark else "#555555"
    bg_col = "black" if dark else "white"

    ax.axhline(1.0, color=ref_col, linestyle=":", alpha=0.55, zorder=0)
    ax.axhline(0.0, color="#888888", linestyle="-", alpha=0.35, zorder=0)

    diams = df["diameter_um"].to_numpy(dtype=float)
    if dark:
        categories = [
            (0.0, nem_col, "#FB923C", 0.25, "#FDBA74", "#FDBA74"),
            (1.0, pol_col, "#A78BFA", 0.25, "#C4B5FD", "#C4B5FD"),
        ]
    else:
        categories = [
            (0.0, nem_col, "#FED7AA", 0.50, "#F97316", "#EA580C"),
            (1.0, pol_col, "#DDD6FE", 0.50, "#8B5CF6", "#7C3AED"),
        ]

    for cat_x, col_name, fill_col, fill_alpha, stroke_col, text_col in categories:
        vals = df[col_name].to_numpy(dtype=float)
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

        ax.boxplot(
            [vals],
            positions=[cat_x],
            widths=0.56,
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
                markersize=4.5,
                markerfacecolor=color,
                markeredgecolor=edge_col,
                alpha=0.92,
                zorder=4,
            )

        ax.text(
            cat_x, 0.94,
            rf"${mean:.2f} \pm {sd:.2f}$",
            ha="center", va="center", color=text_col, zorder=5,
        )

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

    #ax.legend(
    #    handles=handles,
    #    loc="lower left",
    #    ncol=2,
    #    framealpha=0.88,
    #    markerscale=0.85,
    #    handlelength=1.0,
    #    handletextpad=0.35,
    #    columnspacing=0.7,
    #    facecolor=bg_col,
    #)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Nematic\n" + r"$S_{\mathrm{global}}$", "Polar\n" + r"$\Phi_{\mathrm{global}}$"])
    for tick_label, (_, _, _, _, _, text_col) in zip(ax.get_xticklabels(), categories):
        tick_label.set_color(text_col)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-0.04, 1.07)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Global Order Parameter")
