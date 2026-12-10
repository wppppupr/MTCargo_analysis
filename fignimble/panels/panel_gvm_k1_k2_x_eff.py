"""Single-axis GvM coupling parameters (kappa_1, kappa_2) vs x_eff = d_eff / xi (h = 100 nm)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_panel_gvm_k1_k2_base", Path(__file__).resolve().parent / "panel_gvm_k1_k2.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def source_data(xscale="log", xlim=None):
    return _base.source_data(x_mode="x_eff", xscale=xscale, xlim=xlim)


def draw(fig, xscale="log", xlim=None):
    _base.draw(fig, x_mode="x_eff", xscale=xscale, xlim=xlim)
