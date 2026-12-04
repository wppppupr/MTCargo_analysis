from fignimble import *
from style import STYLE

fig = Figure(width=183, height=120, style=STYLE)
fig.panel("panels/panel_p_theta_histogram.py",w=90, h=55)
fig.panel("panels/panel_potential_cargo_theta.py", x=93, y=0, w=90, h=55)
fig.panel("panels/panel_potential_depth.py", x=0, y=60, w=90, h=60)
fig.panel("panels/panel_c_moments.py", x=103, y=60)