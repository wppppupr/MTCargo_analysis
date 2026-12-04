from fignimble import *
from style import STYLE

fig = Figure(width=183, height=60, style=STYLE)

fig.panel("panels/panel_p_mt_theta_histogram.py", x=0, y=0, w=60, h=60)
fig.panel("panels/panel_dpi.py", x=62.1, y=0, w=60, h=60)
fig.panel("panels/panel_eta.py", x=123.2, y=0, w=60, h=60)