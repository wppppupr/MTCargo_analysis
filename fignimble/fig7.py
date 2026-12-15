from fignimble import *
from style import STYLE

fig = Figure(width=178, height=90, style=STYLE)

#fig.panel("panels/panel_kl_divergence.py", x=0, y=0, w=60, h=60)
fig.panel("panels/panel_p_mt_theta_histogram.py", x=0, y=40.1, w=55, h=50)
fig.panel("panels/panel_p_mt_theta_legend.py", label=None, x=9.3, y=32.7, w=31.9, h=47.6)
fig.panel("panels/panel_dpi_xi_perp.py", x=55, y=40.1, w=55.5, h=50)
fig.panel("panels/panel_eta_xi_perp_logx.py", x=111.7, y=40.1, w=66.4, h=50)
fig.image("images/fig7a.pdf", x=44.3, y=3.4, w=89.4)
fig.text("$\overset{\ }{D_\mathrm{KL}^\mathrm{MT}}$", y=46.9, x=102.06, color="#117733")
fig.text("$\overset{\ }{D_\mathrm{KL}^\mathrm{c}}$", y=70.7, x=102.06, color="#882255")
