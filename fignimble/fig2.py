from fignimble import *
from style import STYLE

fig = Figure(width=183, height=120, style=STYLE)
fig.panel("panels/panel_msd.py", x=4.7, y=1.15, w=84.5, h=65.4)
fig.panel("panels/panel_pdf.py", x=95.3, y=2.8, w=78.3, h=57.2)
#fig.panel("panels/panel_ngp.py", x=140.3, y=0, w=35, h=26.5,label=None)
fig.panel("panels/panel_global_order.py", x=7, y=66.55, w=80, h=52.3)
fig.panel("panels/panel_bg_angular_correlation_cr.py", x=95.3, y=65.4, w=80, h=52.3)
fig.panel("panels/panel_xi_vs_radius.py", x=148.7, y=66.5, label=None, w=31, h=26.2)