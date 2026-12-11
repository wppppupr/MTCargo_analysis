from fignimble import *
from style import STYLE

fig = Figure(width=178, height=120, style=STYLE)

fig.panel("panels/panel_msad.py", x=0, y=5.7, w=89, h=60)
fig.panel("panels/panel_dr_loglog_se.py", x=89, y=65.7, w=89, h=60)
fig.panel("panels/panel_dr_boxswarm.py", x=95, y=5.7, w=68.7, h=60)