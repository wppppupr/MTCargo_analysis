from fignimble import *
from style import STYLE

fig = Figure(width=178, height=120, style=STYLE)
fig.panel("panels/panel_pe_eff.py",w=55, h=55, x=28.6, y=25.3)
fig.panel("panels/panel_pe_vs_tau.py", x=86.9, y=25.3, w=55, h=55)