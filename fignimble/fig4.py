from fignimble import *
from style import STYLE

fig = Figure(width=178, height=120, style=STYLE)

fig.panel("panels/panel_kl_divergence.py", x=0, y=0, w=60, h=60)
fig.panel("panels/panel_p_mt_theta_histogram.py", x=60, y=1.6, w=55, h=60)
fig.panel("panels/panel_dpi.py", x=63.2, y=61.6, w=60, h=60)
fig.panel("panels/panel_eta.py", x=123.2, y=60, w=60, h=60)