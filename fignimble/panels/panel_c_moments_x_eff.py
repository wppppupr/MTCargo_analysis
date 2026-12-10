"""Single-axis angular moments (m1, m2) vs x_eff = d_eff / xi (h = 100 nm)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_panel_c_moments_base", Path(__file__).resolve().parent / "panel_c_moments.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def source_data(xscale="log", xlim=None, yscale="linear", ylim=None, show_guides=False):
    return _base.source_data(
        x_mode="x_eff", xscale=xscale, xlim=xlim, yscale=yscale, ylim=ylim, show_guides=show_guides,
    )


def draw(fig, xscale="log", xlim=None, yscale="linear", ylim=None, show_guides=False):
    _base.draw(
        fig, x_mode="x_eff", xscale=xscale, xlim=xlim, yscale=yscale, ylim=ylim, show_guides=show_guides,
    )
