from fignimble import *
from style import STYLE

fig = Figure(width=85, height=120, style=STYLE)
fig.panel("panels/panel_msd.py", x=0, y=4.5, w=84.5, h=68.8)
fig.panel("panels/panel_pdf.py", x=0.3, y=71.8, w=84.8, h=48.2)
#fig.panel("panels/panel_ngp.py", x=43.95, y=68.4, w=40.8, h=50)