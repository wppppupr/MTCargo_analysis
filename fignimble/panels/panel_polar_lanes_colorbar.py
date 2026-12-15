"""Standalone diverging BrBG colorbar for polar lane velocity projection u_parallel."""

from panels.panel_polar_lanes_common import draw_polar_lanes_colorbar


def draw(
    fig,
    vmax: float = 0.40,
    orientation: str = "vertical",
    label: str = r"$u_\parallel = \mathbf{u}\cdot\hat{\mathbf{n}}\ [\mu\mathrm{m/s}]$",
):
    draw_polar_lanes_colorbar(
        fig,
        vmax=vmax,
        orientation=orientation,
        label=label,
    )
