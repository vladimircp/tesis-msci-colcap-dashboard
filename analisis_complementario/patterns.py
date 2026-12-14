import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
UP='#2E7D32'; DN='#C62828'; GR='#555555'
def candle(ax,x,o,h,l,c,w=0.6,alpha=1):
    col=UP if c>=o else DN
    ax.plot([x,x],[l,h],color=GR,lw=1.2,zorder=1)
    ax.add_patch(Rectangle((x-w/2,min(o,c)),w,max(abs(c-o),0.15),facecolor=col,edgecolor=GR,lw=1,zorder=2,alpha=alpha))
def base(ax,title):
    ax.set_title(title,fontsize=10.5,loc='left'); ax.set_xticks([]); ax.set_ylabel('Precio'); 
    for s in ['top','right']: ax.spines[s].set_visible(False)
ctx=[(12,12.3,11.2,11.4),(11.4,11.6,10.6,10.8),(10.8,11.0,10.0,10.2),(10.2,10.4,9.4,9.6)]
# Hammer
fig,ax=plt.subplots(figsize=(6.2,3.3))
for i,k in enumerate(ctx): candle(ax,i,*k,alpha=0.45)
candle(ax,4,9.15,9.5,7.9,9.4)
ax.annotate('',xy=(4.55,7.9),xytext=(4.55,9.15),arrowprops=dict(arrowstyle='<->',color='k'))
ax.text(4.65,8.5,'Sombra inferior\n≥ 2 × cuerpo',fontsize=8.5,va='center')
ax.text(4.65,9.6,'Sombra superior ≤ cuerpo',fontsize=8.5)
ax.text(0,7.95,'Tramo bajista previo:\nClose(t−1) < Close(t−6)',fontsize=8.5)
ax.set_xlim(-0.6,6.6); ax.set_ylim(7.6,12.6); base(ax,'Martillo (señal en la vela t)')
fig.tight_layout(); fig.savefig('fig_hammer.png',dpi=200); plt.close(fig)
# Engulfing
fig,ax=plt.subplots(figsize=(6.2,3.3))
for i,k in enumerate(ctx[:3]): candle(ax,i,*k,alpha=0.45)
candle(ax,3,10.1,10.3,9.5,9.7); candle(ax,4,9.55,10.6,9.4,10.45)
ax.text(2.4,10.75,'Vela t−1 bajista',fontsize=8.5); ax.text(4.4,9.2,'Vela t alcista:\nOpen(t) ≤ Close(t−1)\nClose(t) ≥ Open(t−1)\ncuerpo(t) > cuerpo(t−1)',fontsize=8.5,va='top')
ax.set_xlim(-0.6,6.6); ax.set_ylim(8.2,12.6); base(ax,'Envolvente alcista (dos velas)')
fig.tight_layout(); fig.savefig('fig_engulfing.png',dpi=200); plt.close(fig)
# Morning star
fig,ax=plt.subplots(figsize=(6.2,3.3))
for i,k in enumerate(ctx[:3]): candle(ax,i,*k,alpha=0.45)
candle(ax,3,10.3,10.4,9.0,9.1); candle(ax,4,8.95,9.05,8.6,8.8); candle(ax,5,8.9,10.0,8.85,9.9)
ax.axhline((10.3+9.1)/2,xmin=0.45,xmax=0.9,ls='--',color='k',lw=0.8); ax.text(5.45,9.75,'Mitad del cuerpo\nde la vela t−2',fontsize=8.5)
ax.text(2.2,8.55,'t−2: bajista amplia\nt−1: cuerpo pequeño ≤ 50 %, bajo Close(t−2)\nt: alcista, cierra sobre la mitad de t−2',fontsize=8.5,va='top')
ax.set_xlim(-0.6,7.2); ax.set_ylim(7.4,12.6); base(ax,'Estrella de la mañana (tres velas)')
fig.tight_layout(); fig.savefig('fig_morningstar.png',dpi=200); plt.close(fig)
