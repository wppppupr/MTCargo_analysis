"""The look every figure of this project shares: font, text size, line widths and panel labels.
Change it here and every figure follows."""
try:
    from fignimble import *
    _HAS_FIGNIMBLE = True
except ImportError:
    _HAS_FIGNIMBLE = False

TOL_MUTED = ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499"]
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
MY_SET = ["#0072B2", "#56B4E9", "#009E73", "#999933", "#E59F00", "#D55E00"]
COOL_SEQ = ["#081D58", "#253494", "#225EA8", "#1D91C0", "#41B6C4", "#7FCDBB"]
CIVIDIS = ["#00224e", "#2e416d", "#5c616e", "#838179", "#afa471", "#dfca57"]
CIVIDIS_R = list(reversed(CIVIDIS))

PALETTES = {
    "tol_muted": TOL_MUTED,
    "okabe-ito": OKABE_ITO,
    "my_set": MY_SET,
    "cool_seq": COOL_SEQ,
    "cividis": CIVIDIS,
    "cividis_r": CIVIDIS_R,
}

# Switch palette here: "cividis_r", "cividis", "cool_seq", "my_set", "tol_muted", or "okabe-ito"
PALETTE_NAME = "cividis_r"
ACTIVE_PALETTE = PALETTES[PALETTE_NAME]

# Semantic colors matching microscopy (MT = green, Cargo = wine-magenta)
COLOR_MT = "#117733"        # Microtubule / flow / geometry (matches GFP MTs & DPI D_MT)
COLOR_CARGO = "#882255"     # Cargo / mechanics / observed D_KL (matches cargo bead & DPI D_KL)
COLOR_TOTAL = "#111827"     # Combined / total / 1st / polar (charcoal black)

# Mode / order decomposition colors (disjoint from cividis, MT-green, and cargo-magenta)
COLOR_POLAR = "#6D28D9"     # 1st polar component D_KL^(1) (royal purple)
COLOR_NEMATIC = "#EA580C"   # 2nd / nematic mode (vermilion orange)
COLOR_RESIDUAL = "#64748B"  # Higher-order residual (cool slate gray)

METRIC_PALETTE = [COLOR_TOTAL, COLOR_NEMATIC, COLOR_POLAR, COLOR_RESIDUAL]

BEAD_STYLE_BY_NAME = {
    "beads06um": (ACTIVE_PALETTE[0], "o"),
    "beads1um":  (ACTIVE_PALETTE[1], "^"),
    "beads3um":  (ACTIVE_PALETTE[2], "s"),
    "beads5um":  (ACTIVE_PALETTE[3], "p"),
    "beads7um":  (ACTIVE_PALETTE[4], "h"),
    "beads20um": (ACTIVE_PALETTE[5], "D"),
}

BEAD_STYLE_BY_DIAM = {
    0.63: (ACTIVE_PALETTE[0], "o"),
    1.18: (ACTIVE_PALETTE[1], "^"),
    3.37: (ACTIVE_PALETTE[2], "s"),
    5.00: (ACTIVE_PALETTE[3], "p"),
    7.24: (ACTIVE_PALETTE[4], "h"),
    20.0: (ACTIVE_PALETTE[5], "D"),
}

# ColorBrewer BuGn-based sequential palette for MT-only (cargo-free) landscapes & PDFs
MT_BUGN_PALETTE = ["#66c2a4", "#41ae76", "#238b45", COLOR_MT, "#005824", "#00361a"]

MT_BEAD_STYLE_BY_NAME = {
    "beads06um": (MT_BUGN_PALETTE[0], "o"),
    "beads1um":  (MT_BUGN_PALETTE[1], "^"),
    "beads3um":  (MT_BUGN_PALETTE[2], "s"),
    "beads5um":  (MT_BUGN_PALETTE[3], "p"),
    "beads7um":  (MT_BUGN_PALETTE[4], "h"),
    "beads20um": (MT_BUGN_PALETTE[5], "D"),
}

MT_BEAD_STYLE_BY_DIAM = {
    0.63: (MT_BUGN_PALETTE[0], "o"),
    1.18: (MT_BUGN_PALETTE[1], "^"),
    3.37: (MT_BUGN_PALETTE[2], "s"),
    5.00: (MT_BUGN_PALETTE[3], "p"),
    7.24: (MT_BUGN_PALETTE[4], "h"),
    20.0: (MT_BUGN_PALETTE[5], "D"),
}


def _resolve_bead_style(by_name, by_diam, default_color, d_um=None, bead_name=None):
    if bead_name is not None and bead_name in by_name:
        return by_name[bead_name]
    if d_um is not None:
        d_val = float(d_um)
        closest = min(by_diam.keys(), key=lambda k: abs(k - d_val))
        return by_diam[closest]
    return default_color, "o"


def get_bead_style(d_um=None, bead_name=None):
    """Return (color, marker) matching the active palette and bead marker convention."""
    return _resolve_bead_style(
        BEAD_STYLE_BY_NAME, BEAD_STYLE_BY_DIAM, ACTIVE_PALETTE[0], d_um=d_um, bead_name=bead_name
    )


def get_mt_bead_style(d_um=None, bead_name=None):
    """Return (color, marker) using the ColorBrewer BuGn sequential palette for MT-only plots."""
    return _resolve_bead_style(
        MT_BEAD_STYLE_BY_NAME, MT_BEAD_STYLE_BY_DIAM, MT_BUGN_PALETTE[0], d_um=d_um, bead_name=bead_name
    )


# APS publication figure column widths (mm) & raster resolution guidelines
APS_SINGLE_COL_MM = 86.0     # ~8.5-8.6 cm (3 3/8 in)
APS_ONE_HALF_COL_MM = 128.0  # 1.5-column width
APS_DOUBLE_COL_MM = 178.0    # ~17-18 cm (2-column width)
APS_MIN_DPI = 300
APS_EXPORT_DPI = 600


if _HAS_FIGNIMBLE:
    STYLE = Style(
        font="Arial",
        size=8,            # cap height ~2.02 mm >= 2 mm APS minimum (7-9 pt range)
        min_font=7,
        linewidth=0.9,     # axes & frames 0.75-1.2 pt (>= 0.5 pt min)
        min_dpi=APS_MIN_DPI,
        labels=Labels(format="({})", case="lower", size=9, weight="bold", dx=-0.1, dy=-3.5),
        palette=ACTIVE_PALETTE,
        despine=True,
        rc={
            "lines.linewidth": 1.5,        # data curves 1.2-2.0 pt (>= 0.5 pt min)
            "lines.markersize": 4.0,       # diameter ~1.41 mm >= 1 mm guideline
            "lines.markeredgewidth": 0.6,  # >= 0.5 pt
            "patch.linewidth": 0.9,
            "errorbar.capsize": 2.5,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "figure.dpi": APS_MIN_DPI,
            "savefig.dpi": APS_EXPORT_DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        },
    )
