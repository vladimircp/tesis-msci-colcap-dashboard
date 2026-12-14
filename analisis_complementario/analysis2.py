import pipeline as P, pickle, numpy as np, pandas as pd, time
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
rng=np.random.default_rng(7)
base=pickle.load(open('base.pkl','rb'))
raw=P.load_raw('acciones.xlsx')
p=P.Params(); R={}
# ---------- I. PCA standardized ----------
rows=[]
for s,r in base.items():
    tr=r['models']['split'][0]; X=r['feat'][P.FINAL_FEATURES].iloc[:tr].astype(float)
    ev=PCA().fit(StandardScaler().fit_transform(X)).explained_variance_ratio_
    ev0=r['pca']['explained']
    cum=np.cumsum(ev); k=int(np.searchsorted(cum,0.8)+1)
    rows.append(dict(Emisor=r['name'],PC1_cov=ev0[0]*100,PC5_cov=np.cumsum(ev0)[4]*100,PC1_std=ev[0]*100,PC5_std=cum[4]*100,k80_std=k))
R['PCA']=pd.DataFrame(rows); print(R['PCA'])
# ---------- E. backtest: open execution + GMF 4x1000; G. random-timing benchmark ----------
def bt_open(sig,val,comm=0.0015,gmf=0.004):
    c0=val['Close'].values; o1=val['Open_next'].values; c1=val['Close_next'].values
    on=o1/c0-1; idr=c1/o1-1
    pos=sig.astype(float); prev=np.concatenate([[0.0],pos[:-1]])
    r=(1+prev*on)*(1+pos*idr)-1
    ch=np.abs(pos-prev); exits=np.clip(prev-pos,0,None)
    r=r-ch*comm-exits*gmf
    # liquidation at end if still holding
    if pos[-1]==1: r[-1]-= (comm+gmf)
    return r
def stats(r):
    eq=np.cumprod(1+r); pk=np.maximum.accumulate(np.concatenate([[1],eq]))
    mdd=(np.concatenate([[1],eq])/pk-1).min(); sd=r.std(ddof=1)
    return eq[-1]-1, mdd, (r.mean()/sd*np.sqrt(252) if sd>1e-12 else np.nan)
rowsE=[];rowsG=[]
for s,r in base.items():
    feat=r['feat'].copy(); tr,te,n=r['models']['split']
    feat['Open_next']=feat['Open'].shift(-1); feat['Close_next']=feat['Close'].shift(-1)
    # last row: Open_next unknown -> use close (ret_next defined by Close)
    cl,_=P.clean_asset(raw,s,p); cmap=cl.set_index('Date')
    feat['Open_next']=feat['Date_next'].map(cmap['Open']); feat['Close_next']=feat['Date_next'].map(cmap['Close'])
    val=feat.iloc[te:n].reset_index(drop=True)
    for name in P.MODEL_ORDER+['Buy & Hold']:
        sig=np.ones(len(val)) if name=='Buy & Hold' else r['models']['models'][name]['val_pred']
        base_r,_=P.strategy_returns(sig,val,p)
        b=stats(base_r)
        ro=bt_open(sig,val,gmf=0.0); o=stats(ro)
        rg=bt_open(sig,val,gmf=0.004); g=stats(rg)
        rc=P.strategy_returns(sig,val,p)[0]-np.clip(np.concatenate([[0.0],sig[:-1].astype(float)])-sig,0,None)*0.004
        if sig[-1]==1: rc[-1]-=0.004
        c=stats(rc)
        rowsE.append(dict(Emisor=r['name'],Modelo=name,Ret_base=b[0],Ret_cierre_gmf=c[0],Ret_apertura=o[0],Ret_apertura_gmf=g[0],MDD_base=b[1],MDD_ap_gmf=g[1],Expo=sig.mean(),Trades=int(np.abs(np.diff(np.concatenate([[0],sig]))).sum())))
        if name!='Buy & Hold' and 0<sig.mean()<1:
            sh=b[2]; md=b[1]; ret=b[0]; cnt_sh=cnt_md=cnt_r=0; B=2000
            for _ in range(B):
                ps=rng.permutation(sig)
                rr,_=P.strategy_returns(ps,val,p); st=stats(rr)
                cnt_sh+= (st[2]>=sh) if not np.isnan(st[2]) else 0; cnt_md+= st[1]>=md; cnt_r+=st[0]>=ret
            rowsG.append(dict(Emisor=r['name'],Modelo=name,Expo=sig.mean(),Ret=ret,MDD=md,Sharpe=sh,p_Sharpe=(cnt_sh+1)/(B+1),p_Ret=(cnt_r+1)/(B+1),p_MDD=(cnt_md+1)/(B+1)))
    print(s,'E/G ok',flush=True)
R['E']=pd.DataFrame(rowsE); R['G']=pd.DataFrame(rowsG)
pickle.dump(R,open('R2.pkl','wb'))
# ---------- D. sensitivity: open reconstruction / control volume ----------
rowsD=[]
for lab,pp in [('Base',p),('Sin reconstrucción de apertura',P.Params(rebuild_open=False)),('Volumen de control = 1',P.Params(control_volume=1)),('Volumen de control = 1,000,000',P.Params(control_volume=1_000_000))]:
    for s in P.THESIS_ASSETS:
        if lab=='Base': rr=base[s]
        else:
            cl,_=P.clean_asset(raw,s,pp); f=P.compute_features(cl,pp); mm=P.train_models(f,pp); rr={'feat':f,'models':mm,'name':P.THESIS_ASSETS[s]}
        f=rr['feat']; tr=rr['models']['split'][0]
        pre=f[f.Date<'2023-01-01']
        for name in P.MODEL_ORDER:
            rowsD.append(dict(Escenario=lab,Emisor=P.THESIS_ASSETS[s],Modelo=name,AUC_val=rr['models']['models'][name]['val']['ROC-AUC'],Patrones_pre2023=int(pre[['Pattern_Hammer','Pattern_Engulfing','Pattern_MorningStar']].sum().sum())))
        print(lab,s,flush=True)
R['D']=pd.DataFrame(rowsD)
pickle.dump(R,open('R2.pkl','wb'))
# ---------- F. walk-forward (expanding window, refit every ~110 sessions, best params fixed) ----------
rowsF=[]
spaces=P.search_spaces(p.seed)
for s,r in base.items():
    feat=r['feat']; tr,te,n=r['models']['split']; y=feat['Target_Up'].values; X=feat[P.FINAL_FEATURES]
    inputs={"LSTM Proxy":P.lagged_matrix(X,p.lstm_window),"GRU Proxy":P.lagged_matrix(X,p.gru_window),"CNN Proxy":P.candle_image(feat,p.cnn_window)}
    cuts=list(range(tr,n,110))+[n]
    for name in P.MODEL_ORDER:
        est0,_=spaces[name]; bp=r['models']['models'][name]['best_params']
        Xm=inputs.get(name,X.values.astype(float)); probs=np.full(n,np.nan); fold_auc=[]
        for a,b in zip(cuts[:-1],cuts[1:]):
            est=clone(est0).set_params(**bp); est.fit(Xm[:a],y[:a]); probs[a:b]=est.predict_proba(Xm[a:b])[:,1]
            if len(np.unique(y[a:b]))>1: fold_auc.append(roc_auc_score(y[a:b],probs[a:b]))
        rowsF.append(dict(Emisor=r['name'],Modelo=name,AUC_wf_total=roc_auc_score(y[tr:n],probs[tr:n]),AUC_wf_val=roc_auc_score(y[te:n],probs[te:n]),AUC_fold_min=min(fold_auc),AUC_fold_max=max(fold_auc),n_folds=len(fold_auc),AUC_fijo_val=r['models']['models'][name]['val']['ROC-AUC']))
    print(s,'F ok',flush=True)
R['F']=pd.DataFrame(rowsF)
pickle.dump(R,open('R2.pkl','wb'))
print('done')
