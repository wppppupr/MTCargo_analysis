from fignimble import *
from style import STYLE

width = 55

fig = Figure(width=178, height=120, style=STYLE)
fig.image("images/beads06um001_scale.pdf", x=0, y=5, w=width)
fig.image("images/beads3um.pdf", x=110, y=5, w=width)
fig.image("images/beads5um003.pdf", x=0, y=64.1, w=width)
fig.image("images/beads7um002.pdf", x=55, y=64.1, w=width)
fig.image("images/beads1um003.pdf", x=55, y=5, w=width)
fig.image("images/beads20um001-2.pdf", x=110.5, y=64.1, w=width)

fig.text("$2R_c=0.6\ \mu\mathrm{m}$", y=56.7, x=20.68)
fig.text("$2R_c=1.2\ \mu\mathrm{m}$", y=56.7, x=76.39)
fig.text("$2R_c=3.4\ \mu\mathrm{m}$", y=56.7, x=132.41)
fig.text("$2R_c=5.0\ \mu\mathrm{m}$", y=114.19, x=20.68)
fig.text("$2R_c=7.2\ \mu\mathrm{m}$", y=114.19, x=83)
fig.text("$2R_c=20\ \mu\mathrm{m}$", y=114.19, x=133.33)
fig.text("$t_\mathrm{min}$", x=171.4, y=109.21)
fig.text("$t_\mathrm{max}$", x=171.4, y=78.72)

fig.image("images/colorbar.pdf", x=165.5, y=80.31, w=5.9, rotation=270, label=None)