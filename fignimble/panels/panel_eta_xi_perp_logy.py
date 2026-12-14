"""Information transfer efficiency eta = D_KL / D_MT vs 2R_c / xi_perp (linear-x, log-y)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_panel_eta_base", Path(__file__).resolve().parent / "panel_eta.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def source_data(yscale="log", xscale="linear", xlim=None, show_legend=False, axis_labels=True):
    return _base.source_data(yscale=yscale, x_mode="xi_perp", xscale=xscale, xlim=xlim, show_legend=show_legend, axis_labels=axis_labels)


def draw(fig, yscale="log", xscale="linear", xlim=None, show_legend=False, axis_labels=True):
    _base.draw(fig, yscale=yscale, x_mode="xi_perp", xscale=xscale, xlim=xlim, show_legend=show_legend, axis_labels=axis_labels)
