from fignimble import *
from style import STYLE

width = 55

fig = Figure(width=178, height=110, style=STYLE)
fig.image("images/beads06um001_scale.pdf", x=1, y=5, w=width)
fig.image("images/beads3um.pdf", x=111, y=5, w=width)
fig.image("images/beads5um003.pdf", x=1, y=58.6, w=width)
fig.image("images/beads7um002.pdf", x=56, y=58.6, w=width)
fig.image("images/beads1um003.pdf", x=56, y=5, w=width)
fig.image("images/beads20um001-2.pdf", x=111, y=58.6, w=width)

fig.text("$2R_c=0.6\ \mu\mathrm{m}$", y=53.53, x=20.39)
fig.text("$2R_c=1.2\ \mu\mathrm{m}$", y=53.53, x=75.89)
fig.text("$2R_c=3.4\ \mu\mathrm{m}$", y=53.53, x=130.39)
fig.text("$2R_c=5.0\ \mu\mathrm{m}$", y=106.62, x=21.7)
fig.text("$2R_c=7.2\ \mu\mathrm{m}$", y=106.62, x=75.89)
fig.text("$2R_c=20\ \mu\mathrm{m}$", y=106.62, x=130.92)
fig.text("$t_\mathrm{min}$", x=172.4, y=103.21)
fig.text("$t_\mathrm{max}$", x=172.4, y=72.72)

fig.image("images/colorbar.pdf", x=166.5, y=74.31, w=5.9, rotation=270, label=None)