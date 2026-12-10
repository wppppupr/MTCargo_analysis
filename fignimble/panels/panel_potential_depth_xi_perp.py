"""Dimensionless effective potential well depth vs 2R_c / xi_perp."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_panel_potential_depth_base", Path(__file__).resolve().parent / "panel_potential_depth.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def source_data(yscale="linear", show_fit=False, xscale="log", xlim=None):
    return _base.source_data(yscale=yscale, show_fit=show_fit, x_mode="xi_perp", xscale=xscale, xlim=xlim)


def draw(fig, yscale="linear", show_fit=False, xscale="log", xlim=None):
    _base.draw(fig, yscale=yscale, show_fit=show_fit, x_mode="xi_perp", xscale=xscale, xlim=xlim)
