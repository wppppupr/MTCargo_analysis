"""Angular moments m1 and m2 vs 2R_c / xi_perp (linear-x, log-y)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_panel_c_moments_base", Path(__file__).resolve().parent / "panel_c_moments.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def source_data(xscale="linear", xlim=None, yscale="log", ylim=None, show_guides=True, show_legend=True, axis_labels=True):
    return _base.source_data(
        x_mode="xi_perp", xscale=xscale, xlim=xlim, yscale=yscale, ylim=ylim, show_guides=show_guides, show_legend=show_legend, axis_labels=axis_labels,
    )


def draw(fig, xscale="linear", xlim=(0, 2.1), yscale="log", ylim=None, show_guides=True, show_legend=False, axis_labels=False):
    _base.draw(
        fig, x_mode="xi_perp", xscale=xscale, xlim=xlim, yscale=yscale, ylim=ylim, show_guides=show_guides, show_legend=show_legend, axis_labels=axis_labels,
    )
