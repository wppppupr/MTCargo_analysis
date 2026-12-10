"""3-term KL divergence decomposition vs 2R_c / xi_perp."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_panel_kl_divergence_base", Path(__file__).resolve().parent / "panel_kl_divergence.py"
)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def source_data(xscale="log", xlim=None):
    return _base.source_data(x_mode="xi_perp", xscale=xscale, xlim=xlim)


def draw(fig, xscale="log", xlim=None):
    _base.draw(fig, x_mode="xi_perp", xscale=xscale, xlim=xlim)
