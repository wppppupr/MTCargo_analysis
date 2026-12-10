"""3-category beeswarm comparison of MT correlation lengths xi_par, xi_iso, and xi_perp."""

from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from style import COLOR_MT, get_bead_style

try:
    from panels.panel_global_order import _beeswarm_offsets, _fmt_diam
except ImportError:
    from panel_global_order import _beeswarm_offsets, _fmt_diam

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False


ROOT = Path(__file__).resolve().parent.parent.parent
EXP_CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_per_experiment.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_per_experiment.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_per_experiment.csv"),
    ROOT / "figure" / "bg_angular_correlation" / "bg_angular_correlation_anisotropy_per_experiment.csv",
]
CURVES_CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_curves.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_curves.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_curves.csv"),
    ROOT / "figure" / "bg_angular_correlation" / "bg_angular_correlation_anisotropy_curves.csv",
]


def _resolve_csv(candidates: list[Path]) -> Path | None:
    return next((p for p in candidates if p.exists()), None)


def source_data(show_legend: bool = True):
    csv_path = _resolve_csv(EXP_CSV_CANDIDATES)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path).sort_values(["diameter_um", "exp_dir"]).reset_index(drop=True)


def draw(fig, show_legend: bool = True):
    """Draw 3-category beeswarm comparison of parallel xi_par, isotropic xi_iso, and perpendicular xi_perp."""
    ax = fig.add_subplot(111)
    csv_path = _resolve_csv(EXP_CSV_CANDIDATES)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\nbg_angular_correlation_anisotropy_per_experiment.csv\nRun analysis/calc_xi_anisotropy.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path).sort_values(["diameter_um", "exp_dir"]).reset_index(drop=True)

    dark = is_dark()
    edge_col = "white" if dark else "#222222"
    bg_col = "black" if dark else "white"
    ratio_col = "#E2E8F0" if dark else "#334155"

    ax.axhline(0.0, color="#888888", linestyle="-", alpha=0.35, zorder=0)

    diams = df["diameter_um"].to_numpy(dtype=float)
    if dark:
        categories = [
            (0.0, "xi_par_um", "#38BDF8", 0.25, "#7DD3FC", "#7DD3FC", 17.8),
            (1.0, "xi_iso_um", "#34D399", 0.25, "#6EE7B7", "#6EE7B7", 10.1),
            (2.0, "xi_perp_um", "#FB923C", 0.25, "#FDBA74", "#FDBA74", 8.3),
        ]
    else:
        categories = [
            (0.0, "xi_par_um", "#BAE6FD", 0.55, "#0284C7", "#0369A1", 17.8),
            (1.0, "xi_iso_um", "#A7F3D0", 0.55, COLOR_MT, "#059669", 10.1),
            (2.0, "xi_perp_um", "#FED7AA", 0.55, "#F97316", "#EA580C", 8.3),
        ]

    for cat_x, col_name, fill_col, fill_alpha, stroke_col, text_col, lbl_y in categories:
        vals = df[col_name].to_numpy(dtype=float)
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

        ax.boxplot(
            [vals],
            positions=[cat_x],
            widths=0.52,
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

        x_offs = _beeswarm_offsets(vals, diams, dx_min=0.07, dy_min=1.05)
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
            cat_x, lbl_y,
            rf"${mean:.2f} \pm {sd:.2f}\,\mu\mathrm{{m}}$",
            ha="center", va="center", color=text_col, zorder=5,
        )

    ratios = df["anisotropy_ratio"].to_numpy(dtype=float)
    r_mean = float(np.mean(ratios))
    r_sd = float(np.std(ratios, ddof=1)) if len(ratios) > 1 else 0.0
    #ax.text(
    #    1.5, 12.2,
    #    rf"$\xi_{{\parallel}} / \xi_{{\perp}} = {r_mean:.2f} \pm {r_sd:.2f}$",
    #    ha="center", va="center", color=ratio_col, zorder=5,
    #)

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
                    markersize=4.3,
                    markerfacecolor=color,
                    markeredgecolor=edge_col,
                    label=rf"{_fmt_diam(d_um)} $\mu$m",
                )
            )
        #ax.legend(handles=handles, loc="upper right", ncol=2, framealpha=0.88, markerscale=0.85, handlelength=1.0, handletextpad=0.35, columnspacing=0.7, facecolor=bg_col,)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([
        "Parallel\n" + r"$\xi_{\parallel}$",
        "Isotropic\n" + r"$\xi_{\mathrm{iso}}$",
        "Perpendicular\n" + r"$\xi_{\perp}$",
    ])
    for tick_label, (_, _, _, _, _, text_col, _) in zip(ax.get_xticklabels(), categories):
        tick_label.set_color(text_col)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.6, 19.8)
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_ylabel(r"Correlation Length $\xi$ [$\mu\mathrm{m}$]")


def draw_curves(fig):
    """Draw pooled directional autocorrelation decay curves C_par(r), C_perp(r), and C_iso(r)."""
    ax = fig.add_subplot(111)
    csv_path = _resolve_csv(CURVES_CSV_CANDIDATES)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\nbg_angular_correlation_anisotropy_curves.csv\nRun analysis/calc_xi_anisotropy.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path)
    sub = df[df["bead_name"] == "pooled"].sort_values("distance_um")
    if sub.empty:
        ax.text(0.5, 0.5, "Missing pooled row in curves CSV", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    dark = is_dark()
    c_par = "#7DD3FC" if dark else "#0284C7"
    c_perp = "#FDBA74" if dark else "#EA580C"
    c_iso = "#CBD5E1" if dark else COLOR_MT
    bg_col = "black" if dark else "white"
    ref_col = "#bbbbbb" if dark else "#555555"

    r = sub["distance_um"].to_numpy(dtype=float)
    specs = [
        ("c_par", c_par, "-", r"$C_{\parallel}(r)$ (along $\hat{\mathbf{n}}$)"),
        ("c_iso", c_iso, ":", r"$C_{\mathrm{iso}}(r)$ (azimuthal avg)"),
        ("c_perp", c_perp, "--", r"$C_{\perp}(r)$ (transverse to $\hat{\mathbf{n}}$)"),
    ]

    ax.axhline(1.0 / np.e, color=ref_col, linestyle="-.", alpha=0.7, zorder=1, label=r"$1/e$ cutoff")
    for prefix, col, ls, label in specs:
        m = sub[f"{prefix}_mean"].to_numpy(dtype=float)
        s = sub[f"{prefix}_sem"].to_numpy(dtype=float)
        pos = m > 1e-3
        ax.fill_between(
            r[pos],
            np.clip(m[pos] - s[pos], 1e-3, None),
            np.clip(m[pos] + s[pos], 1e-3, None),
            color=col, alpha=0.18, edgecolor="none", zorder=2,
        )
        ax.plot(r[pos], m[pos], linestyle=ls, color=col, label=label, zorder=4)

    ax.set_yscale("log")
    ax.set_xlim(0.0, 35.0)
    ax.set_ylim(1e-2, 1.1)
    ax.set_xlabel(r"Distance $r$ [$\mu\mathrm{m}$]")
    ax.set_ylabel(r"Orientation Correlation $C(r)$")
    ax.legend(loc="upper right", framealpha=0.88, handlelength=1.5, facecolor=bg_col)
