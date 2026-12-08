"""Plot exact compositions and E/F/stress supervision in the curated training split."""
from pathlib import Path
import csv
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root/"stats/composition.csv").open() as stream:
    rows = list(csv.DictReader(stream))
height = math.sqrt(3)/2
def xy(ti,al,zr):
    return (al + zr/2, height*zr)

def scatter_area(frames):
    return 13 + np.array(frames)*7

def triangle(ax):
    for i in range(1,5):
        v=i/5
        for a,b in (((v,1-v,0),(v,0,1-v)),((1-v,v,0),(0,v,1-v)),((0,1-v,v),(1-v,0,v))):
            ax.plot(*zip(xy(*a),xy(*b)),color="#dbe1e5",lw=.65,zorder=0)
    ax.plot([0,1,.5,0],[0,0,height,0],color="#5d6873",lw=1,zorder=1)
    for x,y,tag in [(-.02,-.035,"Ti"),(1.02,-.035,"Al"),(.5,height+.035,"Zr")]:
        ax.text(x,y,tag,ha="center",va="center",weight="bold",color="#233640")
    ax.set_aspect("equal");ax.axis("off");ax.set_xlim(-.09,1.09);ax.set_ylim(-.09,height+.09)

fig,axes=plt.subplots(1,2,figsize=(10,5.6))
for ax,key,title,color in zip(axes,("frames","train_full"),("Все принятые в v4 кадры","Train с энергией, силами и напряжениями"),("#346eaa","#ad4917")):
    triangle(ax)
    absent=[r for r in rows if int(r[key])==0]
    present=sorted((r for r in rows if int(r[key])>0),key=lambda r:-int(r[key]))
    for records,muted in ((absent,True),(present,False)):
        if records:
            points=[xy(*(float(r[e+"_at_pct"])/100 for e in ("Ti","Al","Zr"))) for r in records]
            ax.scatter(*zip(*points),s=10 if muted else scatter_area([int(r[key]) for r in records]),
                       facecolor="#c3cbd0" if muted else color,edgecolor="white",linewidth=.4,alpha=.85)
    ax.set_title(title+"\n"+f"{sum(int(r[key]) for r in present)} кадров · {len(present)} сост.",fontsize=12)
fig.text(.5,.13,"Узлы сетки через 20 ат.%. Серые точки справа — составы без полной разметки в train.",ha="center",fontsize=10)
handles=[axes[0].scatter([],[],s=scatter_area(n),facecolor="#586979",linewidth=0) for n in (1,8,36)]
fig.legend(handles,["1 кадр","8 кадров","36 кадров"],loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,.02))
fig.tight_layout(rect=(0,.14,1,.99))
fig.savefig(root/"composition.png",dpi=180,bbox_inches="tight")

