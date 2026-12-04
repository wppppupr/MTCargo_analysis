from fignimble import *
from style import STYLE

fig = Figure(width=183, height=120, style=STYLE)
fig.panel("panels/panel_global_order.py")
fig.panel("panels/panel_bg_angular_correlation_cr.py", x=103)
fig.panel("panels/panel_xi_vs_radius.py", x=154.2, y=0, label=None, w=28.8, h=30)
fig.panel("panels/panel_local_polar.py", x=0, y=60)
fig.panel("panels/panel_local_polar_variance.py", x=103, y=60)

