"""Angular moments m1 and m2 vs 2R_c / xi_perp."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_panel_c_moments_base", Path(__file__).resolve().parent / "panel_c_moments.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def source_data(xscale="linear", xlim=None, yscale="log", ylim=None, show_guides=True):
    return _base.source_data(
        x_mode="xi_perp", xscale=xscale, xlim=xlim, yscale=yscale, ylim=ylim, show_guides=show_guides,
    )


def draw(fig, xscale="linear", xlim=None, yscale="log", ylim=None, show_guides=True):
    _base.draw(
        fig, x_mode="xi_perp", xscale=xscale, xlim=xlim, yscale=yscale, ylim=ylim, show_guides=show_guides,
    )
