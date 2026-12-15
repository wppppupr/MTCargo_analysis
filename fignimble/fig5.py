from fignimble import *
from style import STYLE

fig = Figure(width=85, height=80, style=STYLE)

#fig.image("images/beads06um001_flow.pdf", x=0, y=5.4, w=55)
#fig.panel("panels/panel_global_order.py", x=55, y=5.4, w=49.3, h=46.7)
fig.panel("panels/panel_cr_anisotropy.py", x=0, y=3.3, w=81.6, h=43)
#fig.panel("panels/panel_bg_angular_correlation_cr.py", x=109.3, y=0, w=68.7, h=60)
#fig.panel("panels/panel_xi_vs_radius.py", x=72.75, y=69.4, label=None, w=23.8, h=26.2)
fig.panel("panels/panel_xi_anisotropy.py", x=0, y=46.3, w=85, h=33.7)
fig.text("$\overset{\ }{C_\parallel (r)}$", x=75.63, y=15.67, color="#0284C7")
fig.text("$\overset{\ }{C_\perp (r)}$", x=75.81, y=29.7, color="#EA580C")
fig.text("$\overset{\ }{C_\mathrm{iso} (r)}$", x=75.63, y=22.86, color="#117733")
