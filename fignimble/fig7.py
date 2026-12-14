from fignimble import *
from style import STYLE

fig = Figure(width=178, height=90, style=STYLE)

#fig.panel("panels/panel_kl_divergence.py", x=0, y=0, w=60, h=60)
fig.panel("panels/panel_p_mt_theta_histogram.py", x=0, y=40.1, w=55, h=50)
fig.panel("panels/panel_dpi_xi_perp.py", x=55, y=40.1, w=55, h=50)
fig.panel("panels/panel_eta_xi_perp_logx.py", x=111.7, y=40.1, w=66.4, h=50)
fig.image("images/fig7a.pdf", x=44.3, y=3.4, w=89.4)
