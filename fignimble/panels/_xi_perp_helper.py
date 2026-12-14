"""Shared x-coordinate resolver supporting 2R_c / xi ('xi'), 2R_c / xi_perp ('xi_perp'), and d_eff / xi ('x_eff')."""

from pathlib import Path
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

H_EFF_UM = 0.1  # 100 nm interaction height in micrometers

ROOT = Path(__file__).resolve().parent.parent.parent
ANISO_EXP_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_per_experiment.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_per_experiment.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/bg_angular_correlation/bg_angular_correlation_anisotropy_per_experiment.csv"),
    ROOT / "figure" / "bg_angular_correlation" / "bg_angular_correlation_anisotropy_per_experiment.csv",
]


def _load_xi_perp_lookup() -> dict[str, tuple[float, float]]:
    csv_path = next((p for p in ANISO_EXP_CANDIDATES if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError(
            "Missing bg_angular_correlation_anisotropy_per_experiment.csv. Run analysis/calc_xi_anisotropy.py"
        )
    df_a = pd.read_csv(csv_path)
    df_a["d_over_xi_perp"] = df_a["diameter_um"].astype(float) / df_a["xi_perp_um"].astype(float)
    lookup: dict[str, tuple[float, float]] = {}
    for bname, grp in df_a.groupby("bead_name"):
        vals = grp["d_over_xi_perp"].to_numpy(dtype=float)
        n = len(vals)
        mean = float(np.mean(vals))
        sem = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        lookup[str(bname)] = (mean, sem)
    return lookup


def _compute_x_eff(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """Return x_eff = d_eff / xi with d_eff = 2*sqrt(2*R_c*h) and propagated SEM."""
    d_um = df["diameter_um"].to_numpy(dtype=float)
    scale = 4.0 * np.sqrt(H_EFF_UM / d_um)
    x = scale * df["rc_over_xi"].to_numpy(dtype=float)
    xerr = (
        scale * df["rc_over_xi_sem"].to_numpy(dtype=float)
        if "rc_over_xi_sem" in df.columns
        else None
    )
    return x, xerr


def sort_df_by_x_mode(df: pd.DataFrame, x_mode: str = "xi") -> pd.DataFrame:
    """Sort DataFrame monotonically by the active dimensionless diameter coordinate."""
    if x_mode == "xi":
        return df.sort_values("rc_over_xi").reset_index(drop=True)
    if x_mode == "x_eff":
        x_eff, _ = _compute_x_eff(df)
        out = df.copy()
        out["_x_sort"] = x_eff
        return out.sort_values("_x_sort").drop(columns=["_x_sort"]).reset_index(drop=True)
    if x_mode == "xi_perp":
        lookup = _load_xi_perp_lookup()
        out = df.copy()
        out["_x_sort"] = out["bead_name"].astype(str).map(lambda b: lookup[b][0])
        out = out.sort_values("_x_sort").drop(columns=["_x_sort"]).reset_index(drop=True)
        return out
    raise ValueError(f"Unknown x_mode: {x_mode!r}")


def get_x_arrays(
    df: pd.DataFrame, x_mode: str = "xi"
) -> tuple[np.ndarray, np.ndarray | None, str, str]:
    """Return (x_vals, x_sem_or_None, xlabel, ref_line_label) for the chosen x_mode."""
    if x_mode == "xi":
        x = 2.0 * df["rc_over_xi"].to_numpy(dtype=float)
        xerr = (
            2.0 * df["rc_over_xi_sem"].to_numpy(dtype=float)
            if "rc_over_xi_sem" in df.columns
            else None
        )
        return x, xerr, r"Dimensionless Cargo Diameter $2R_c / \xi$", r"$2R_c / \xi = 1$"

    if x_mode == "x_eff":
        x, xerr = _compute_x_eff(df)
        return x, xerr, r"Effective Contact Diameter $x_{\mathrm{eff}} = d_{\mathrm{eff}} / \xi$", r"$x_{\mathrm{eff}} = 1$"

    if x_mode == "xi_perp":
        lookup = _load_xi_perp_lookup()
        beads = df["bead_name"].astype(str).tolist()
        x = np.array([lookup[b][0] for b in beads], dtype=float)
        xerr = np.array([lookup[b][1] for b in beads], dtype=float)
        return x, xerr, r"Dimensionless Cargo Diameter $2R_c / \xi_{\perp}$", r"$2R_c / \xi_{\perp} = 1$"

    raise ValueError(f"Unknown x_mode: {x_mode!r}")


def set_log_x_axis(
    ax,
    x_mode: str,
    xlabel: str,
    xlim_xi: tuple[float, float],
    xlim_xi_perp: tuple[float, float] = (0.095, 10.5),
    xlim_x_eff: tuple[float, float] = (0.095, 1.18),
    xscale: str = "log",
    xlim: tuple[float, float] | None = None,
    axis_labels: bool = True,
) -> None:
    """Configure x-axis scale ('log' or 'linear') and limits cleanly."""
    if xscale not in ("log", "linear"):
        raise ValueError(f"Unknown xscale: {xscale!r} (expected 'log' or 'linear')")

    ax.set_xscale(xscale)
    if xlim is not None:
        resolved_xlim = tuple(xlim)
    elif xscale == "linear":
        if x_mode == "x_eff":
            resolved_xlim = (0.0, 1.05)
        elif x_mode == "xi_perp":
            resolved_xlim = (0.0, xlim_xi_perp[1])
        else:
            resolved_xlim = (0.0, xlim_xi[1])
    else:
        if x_mode == "xi_perp":
            resolved_xlim = xlim_xi_perp
        elif x_mode == "x_eff":
            resolved_xlim = xlim_x_eff
        else:
            resolved_xlim = xlim_xi

    ax.set_xlim(*resolved_xlim)
    if xscale == "log":
        ax.xaxis.set_minor_formatter(NullFormatter())
    if axis_labels:
        ax.set_xlabel(xlabel)
