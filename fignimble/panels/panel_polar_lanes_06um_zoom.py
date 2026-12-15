"""Polar lanes u_parallel = u . n_hat (60 x 60 um zoomed view) for beads06um001 (2R_c = 0.63 um)."""

from panels.panel_polar_lanes_common import draw_polar_lanes


def draw(
    fig,
    vmax: float = 0.40,
    show_colorbar: bool = False,
    show_scalebar: bool = True,
    show_director: bool = False,
    show_zoom_box: bool = False,
    show_velocity_arrows: bool = True,
    show_cargo_circle: bool = True,
    axis_labels: bool = False,
):
    draw_polar_lanes(
        fig,
        "beads06um001",
        view="zoom",
        vmax=vmax,
        show_colorbar=show_colorbar,
        show_scalebar=show_scalebar,
        show_director=show_director,
        show_zoom_box=show_zoom_box,
        show_velocity_arrows=show_velocity_arrows,
        show_cargo_circle=show_cargo_circle,
        axis_labels=axis_labels,
    )
