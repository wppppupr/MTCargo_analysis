from fignimble import *
from style import STYLE

fig = Figure(width=178, height=150, style=STYLE)
fig.image("images/experiment.pdf", x=0, y=0.0009, w=55.1)
fig.image("images/beads06um001_scale.pdf", x=88, y=0.0009, w=30)
#fig.image("images/beads06um001_flow.pdf", x=148, y=0.0181, w=30)
fig.image("images/beads3um.pdf", x=148, y=0, w=30)
fig.image("images/beads5um003.pdf", x=88, y=25.47, w=30)
fig.image("images/beads7um002.pdf", x=118, y=25.47, w=30)
fig.image("images/beads20um001.pdf", x=148, y=25.47, w=30)
fig.image("images/beads1um003.pdf", x=118, y=0.0009, w=30)
fig.panel("panels/panel_msd.py", x=0, y=83.64, w=84.5, h=65.4)
fig.panel("panels/panel_pdf.py", x=93.1, y=88.9, w=78.3, h=57.2)