from fignimble import *
from style import STYLE

fig = Figure(width=178, height=150, style=STYLE)
fig.image("images/experiment.pdf", x=0, y=3.6, w=55.1)
fig.image("images/beads06um001_scale.pdf", x=51, y=0.0009, w=30)
fig.image("images/beads06um001_flow.pdf", x=148, y=0.0181, w=30)
fig.image("images/beads3um.pdf", x=111, y=0, w=30)
fig.image("images/beads5um003.pdf", x=51, y=25.47, w=30)
fig.image("images/beads7um002.pdf", x=81, y=25.47, w=30)
fig.image("images/beads20um001.pdf", x=111, y=25.47, w=30)
fig.image("images/beads1um003.pdf", x=81, y=0.0009, w=30)
