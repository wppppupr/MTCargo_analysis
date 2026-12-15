from fignimble import *
from style import STYLE

fig = Figure(width=178, height=120, style=STYLE)
fig.panel("panels/panel_p_theta_histogram.py",w=55, h=50, x=64.6, y=5)
fig.panel("panels/panel_potential_cargo_theta.py", x=119.6, y=5, w=55, h=50)
fig.panel("panels/panel_potential_depth_xi_perp_logx.py", x=0.5, y=62.6, w=80, h=55)
fig.panel("panels/panel_c_moments_xi_perp_logx.py", x=80, y=62.6, w=93.2, h=55)
fig.panel("panels/panel_c_moments_xi_perp_logy.py", x=133.4, y=60, w=39.8, h=25.1, label=None)
fig.image("images/fig6a.pdf", x=1.6, y=5, w=60)
fig.panel("panels/panel_bead_legend.py", x=89, y=5, w=36.1, h=29, label=None)
fig.text(r"$\overset{\ }{\propto e^{-x}}\,$", x=161.6, y=61, color="#111827", size=9)
fig.text(r"$\overset{\ }{\propto e^{-2x}}\,$", x=140.66, y=75.1, color="#EA580C", size=9)
#fig.panel("panels/panel_gvm_k1_k2_xi_perp.py", x=53.5, y=90, w=60, h=30)
#fig.panel("panels/panel_gvm_rmse.py", x=113.5, y=60, w=62.5, h=57.7)
