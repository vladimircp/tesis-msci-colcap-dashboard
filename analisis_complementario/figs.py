import pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
base=pickle.load(open('base.pkl','rb')); R1=pickle.load(open('R1.pkl','rb')); A=R1['A']
# Forest plot
emis=['Ecopetrol','Bancolombia','Grupo SURA','ISA','Grupo Nutresa']; mods=['SVM','Random Forest','XGBoost','LSTM Proxy','GRU Proxy','CNN Proxy']
cols={'SVM':'#4C72B0','Random Forest':'#55A868','XGBoost':'#C44E52','LSTM Proxy':'#8172B2','GRU Proxy':'#CCB974','CNN Proxy':'#64B5CD'}
fig,ax=plt.subplots(figsize=(6.5,7.2)); y=0; yt=[];yl=[]
for e in emis:
    for m in mods:
        r=A[(A.Emisor==e)&(A.Modelo==m)].iloc[0]
        ax.plot([r.IC_lo,r.IC_hi],[y,y],color=cols[m],lw=2); ax.plot(r.AUC_val,y,'o',color=cols[m],ms=5)
        yt.append(y); yl.append(f'{e} · {m}'); y-=1
    y-=0.8
ax.axvline(0.5,color='k',ls='--',lw=0.9); ax.set_yticks(yt); ax.set_yticklabels(yl,fontsize=7.5)
ax.set_xlabel('ROC-AUC en validación ex-post (punto) e IC del 95 %')
ax.set_xlim(0.38,0.66); 
for s in ['top','right']: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig('/home/claude/fig/fig_forest.png',dpi=200); plt.close(fig)
# cumulative returns
fig,axs=plt.subplots(3,2,figsize=(6.5,7.6)); axs=axs.ravel()
show={'Benchmark Pasivo (Buy & Hold)':('Buy & Hold','k'),'XGBoost':('XGBoost','#C44E52'),'Random Forest':('Random Forest','#55A868'),'GRU Proxy':('GRU Proxy','#CCB974'),'LSTM Proxy':('LSTM Proxy','#8172B2')}
for k,(s,r) in enumerate(base.items()):
    ax=axs[k]; d=pd.to_datetime(r['bt']['dates'])
    for key,(lab,c) in show.items():
        ax.plot(d,r['bt']['curves'][key]*100,color=c,lw=1.3 if key.startswith('Bench') else 1,label=lab)
    ax.set_title(r['name'],fontsize=9,loc='left'); ax.axhline(0,color='grey',lw=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%y')); ax.tick_params(labelsize=7)
    for s_ in ['top','right']: ax.spines[s_].set_visible(False)
    if k%2==0: ax.set_ylabel('Retorno neto acumulado (%)',fontsize=7.5)
axs[5].axis('off'); h,l=axs[0].get_legend_handles_labels(); axs[5].legend(h,l,loc='center',fontsize=8.5,frameon=False)
fig.tight_layout(); fig.savefig('/home/claude/fig/fig_cumret.png',dpi=200); plt.close(fig)
