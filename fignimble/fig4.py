from fignimble import *
from style import STYLE

fig = Figure(width=178, height=100, style=STYLE)

fig.image("images/beads06um001_flow.pdf", x=0, y=4.3, w=55, h=50)
fig.panel("panels/panel_global_order.py", x=1.8, y=59.1, w=53.2, h=37.3)
fig.panel("panels/panel_flow_colorwheel.py", x=45.1, y=43.5, w=8.5, label=None, h=7.9)
fig.panel("panels/panel_bead_legend.py", x=43.45, y=61, w=36.1, h=29, label=None)
fig.panel("panels/panel_polar_lanes_06um.py", x=61.5, y=4.3, w=55, h=50)
fig.panel("panels/panel_polar_lanes_06um_zoom.py", x=74.7, y=58.8, w=41, h=41)
fig.panel("panels/panel_polar_lanes_5um.py", x=120.7, y=4.3, w=55, h=50)
fig.panel("panels/panel_polar_lanes_5um_zoom.py", x=118, y=58.8, w=41, h=41)
fig.panel("panels/panel_polar_lanes_colorbar.py", x=143.2, y=58.8, w=41.2, h=41, label=None)
#fig.panel("panels/panel_bg_angular_correlation_cr.py", x=109.3, y=0, w=68.7, h=60)
#fig.panel("panels/panel_xi_vs_radius.py", x=72.75, y=69.4, label=None, w=23.8, h=26.2)
#fig.panel("panels/panel_xi_anisotropy.py", x=111.5, y=62.4, w=64.3, h=29.8, label=None)