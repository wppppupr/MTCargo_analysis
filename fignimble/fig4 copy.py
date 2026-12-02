from fignimble import *
from style import STYLE

fig = Figure(width=100, height=60, style=STYLE)

fig.panel("panels/panel_potential_gvm_06um.py", x=0,   y=0.4,  w=36.6, h=30, texts={"ax0.xlabel": ""})
fig.panel("panels/panel_potential_gvm_1um.py", x=39.5,   y=0.4,  w=30, h=30, texts={"ax0.ylabel": "", "ax0.xlabel": ""})
fig.panel("panels/panel_potential_gvm_3um.py", x=69.5,   y=0.4,  w=30, h=30, texts={"ax0.ylabel": "", "ax0.xlabel": ""})
fig.panel("panels/panel_potential_gvm_5um.py", x=0,   y=30,  w=36.6, h=30)
fig.panel("panels/panel_potential_gvm_7um.py", x=39.5,   y=30,  w=30, h=30, texts={"ax0.ylabel": ""})
fig.panel("panels/panel_potential_gvm_20um.py", x=69.5,   y=30,  w=30, h=30, texts={"ax0.ylabel": ""})