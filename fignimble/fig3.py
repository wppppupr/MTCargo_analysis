from fignimble import *
from style import STYLE

fig = Figure(width=178, height=120, style=STYLE)
fig.panel("panels/panel_p_theta_histogram.py",w=55, h=55, x=0, y=0)
fig.panel("panels/panel_potential_cargo_theta.py", x=58, y=0, w=55, h=55)
fig.panel("panels/panel_potential_depth_xi_perp.py", x=0, y=57.2, w=60, h=55)
fig.panel("panels/panel_c_moments_xi_perp.py", x=61.9, y=60, w=60, h=52.2)
#fig.panel("panels/panel_gvm_k1_k2_xi_perp.py", x=53.5, y=90, w=60, h=30)
#fig.panel("panels/panel_gvm_rmse.py", x=113.5, y=60, w=62.5, h=57.7)
