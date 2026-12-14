from fignimble import *
from style import STYLE

fig = Figure(width=178, height=80, style=STYLE)

fig.image("images/beads06um001_flow.pdf", x=0, y=3.9, h=75, w=84.7)
fig.panel("panels/panel_mt_orientation_radar.py", x=84.7, y=3.9, w=50.2, h=43.3)
fig.panel("panels/panel_global_order.py", x=134.9, y=7.6, w=43.1, h=68.6)
fig.image("images/wheel_flow.pdf", x=84.7, y=63.6, w=12.6, label=None)
fig.panel("panels/panel_bead_legend.py", x=98.8, y=51, w=36.1, h=29, label=None)
#fig.panel("panels/panel_cr_anisotropy.py", x=93.3, y=30, w=68.7, h=60)
#fig.panel("panels/panel_bg_angular_correlation_cr.py", x=109.3, y=0, w=68.7, h=60)
#fig.panel("panels/panel_xi_vs_radius.py", x=72.75, y=69.4, label=None, w=23.8, h=26.2)
#fig.panel("panels/panel_xi_anisotropy.py", x=111.5, y=62.4, w=64.3, h=29.8, label=None)