"""Effective 1-step Peclet number Pe_eff = v_eff * dt / sigma vs 2R_c / xi_perp."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_panel_pe_eff_base", Path(__file__).resolve().parent / "panel_pe_eff.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def source_data(xscale="log", xlim=None, yscale="linear", ylim=None):
    return _base.source_data(x_mode="xi_perp", xscale=xscale, xlim=xlim, yscale=yscale, ylim=ylim)


def draw(fig, xscale="log", xlim=None, yscale="linear", ylim=None):
    _base.draw(fig, x_mode="xi_perp", xscale=xscale, xlim=xlim, yscale=yscale, ylim=ylim)
