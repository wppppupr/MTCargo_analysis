"""Global nematic director n_hat double-arrow indicator for beads5um003."""

from panels.panel_polar_lanes_common import draw_polar_lanes_director


def draw(fig, show_signs: bool = True, show_angle: bool = False):
    draw_polar_lanes_director(
        fig,
        "beads5um003",
        show_signs=show_signs,
        show_angle=show_angle,
    )
