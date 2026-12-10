from fignimble import *
from style import STYLE

fig = Figure(width=178, height=120, style=STYLE)

fig.image("images/beads06um001_flow.pdf", x=0, y=0, h=60)
fig.panel("panels/panel_global_order.py", x=60, y=0, w=49.3, h=60)
fig.panel("panels/panel_eta_x_eff.py", x=109.3, y=0, w=68.7, h=60)