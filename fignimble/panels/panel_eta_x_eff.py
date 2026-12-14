"""Model-free information transfer efficiency eta vs x_eff = d_eff / xi (h = 100 nm)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_panel_eta_base", Path(__file__).resolve().parent / "panel_eta.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def source_data(yscale="linear", xscale="log", xlim=None, show_legend=False, axis_labels=True):
    return _base.source_data(yscale=yscale, x_mode="x_eff", xscale=xscale, xlim=xlim, show_legend=show_legend, axis_labels=axis_labels)


def draw(fig, yscale="linear", xscale="log", xlim=None, show_legend=False, axis_labels=True):
    _base.draw(fig, yscale=yscale, x_mode="x_eff", xscale=xscale, xlim=xlim, show_legend=show_legend, axis_labels=axis_labels)
