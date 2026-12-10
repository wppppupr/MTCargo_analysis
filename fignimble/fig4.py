from fignimble import *
from style import STYLE

fig = Figure(width=178, height=120, style=STYLE)

#fig.panel("panels/panel_kl_divergence.py", x=0, y=0, w=60, h=60)
fig.panel("panels/panel_p_mt_theta_histogram.py", x=0, y=1.6, w=55, h=60)
fig.panel("panels/panel_dpi_xi_perp.py", x=59, y=1.6, w=60, h=60)
fig.panel("panels/panel_eta_xi_perp.py", x=119, y=1.6, w=60, h=60)