import pipeline as P, pickle, numpy as np, pandas as pd, time, copy, json
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, f1_score, balanced_accuracy_score
from sklearn.decomposition import PCA
from sklearn.base import clone
rng=np.random.default_rng(42)
base=pickle.load(open('base.pkl','rb'))
raw=P.load_raw('acciones.xlsx')
p=P.Params()
R={}
# ---------- A. CI & permutation for AUC, B. threshold on test ----------
def block_boot_auc(y,s,B=2000,bl=10):
    n=len(y); nb=int(np.ceil(n/bl)); out=[]
    for _ in range(B):
        st=rng.integers(0,n-bl+1,nb); idx=np.concatenate([np.arange(a,a+bl) for a in st])[:n]
        yy=y[idx]
        if yy.min()==yy.max(): continue
        out.append(roc_auc_score(yy,s[idx]))
    return np.percentile(out,[2.5,97.5])
def perm_p(y,s,B=2000):
    a=roc_auc_score(y,s); c=0
    for _ in range(B):
        c+= roc_auc_score(rng.permutation(y),s)>=a
    return (c+1)/(B+1)
rowsA=[];rowsB=[]
spaces=P.search_spaces(p.seed)
for s,r in base.items():
    feat=r['feat']; tr,te,n=r['models']['split']; y=feat['Target_Up'].values
    X=feat[P.FINAL_FEATURES]
    inputs={"LSTM Proxy":P.lagged_matrix(X,p.lstm_window),"GRU Proxy":P.lagged_matrix(X,p.gru_window),"CNN Proxy":P.candle_image(feat,p.cnn_window)}
    for name in P.MODEL_ORDER:
        m=r['models']['models'][name]
        yv=y[te:n]; pv=m['val_prob']
        lo,hi=block_boot_auc(yv,pv); pp=perm_p(yv,pv)
        rowsA.append(dict(Emisor=r['name'],Modelo=name,AUC_test=m['test']['ROC-AUC'],AUC_val=m['val']['ROC-AUC'],IC_lo=lo,IC_hi=hi,p_perm=pp,n_val=n-te))
        # refit best model to get test probabilities (deterministic)
        est,_=spaces[name]; est=clone(est).set_params(**m['best_params'])
        Xm=inputs.get(name,X.values.astype(float)); est.fit(Xm[:tr],y[:tr])
        pt=est.predict_proba(Xm[tr:te])[:,1]; pv2=est.predict_proba(Xm[te:n])[:,1]
        fpr,tpr,th=roc_curve(y[tr:te],pt); j=np.argmax(tpr-fpr); thr=float(np.clip(th[j],0,1))
        pred=(pv2>=thr).astype(int)
        val=feat.iloc[te:n].reset_index(drop=True)
        ret,trades=P.strategy_returns(pred,val,p); rm=P.risk_metrics(ret,p,trades)
        rowsB.append(dict(Emisor=r['name'],Modelo=name,Umbral=thr,Exactitud=accuracy_score(yv,pred),BalAcc=balanced_accuracy_score(yv,pred),F1=f1_score(yv,pred,zero_division=0),PredAlza=pred.mean()*100,Retorno=rm['Retorno'],MDD=rm['MDD'],Sharpe=rm['Sharpe'],check=np.allclose(pv,pv2)))
    print(s,'A/B ok',flush=True)
A=pd.DataFrame(rowsA)
# Holm
order=np.argsort(A.p_perm.values); m=len(A); adj=np.empty(m); prev=0
for k,i in enumerate(order):
    v=min(1,(m-k)*A.p_perm.values[i]); prev=max(prev,v); adj[i]=prev
A['p_holm']=adj
R['A']=A; R['B']=pd.DataFrame(rowsB)
# ---------- C. target composition and target without zero-return days ----------
rowsC=[];rowsC2=[]
for s,r in base.items():
    feat=r['feat']; tr,te,n=r['models']['split']
    for nm,sl in [('train',slice(0,tr)),('test',slice(tr,te)),('val',slice(te,n))]:
        f=feat.iloc[sl]
        rowsC.append(dict(Emisor=r['name'],Conjunto=nm,Alza=(f.Ret_next>0).mean()*100,Baja=(f.Ret_next<0).mean()*100,Cero=(f.Ret_next==0).mean()*100))
    f2=feat[feat.Ret_next!=0].reset_index(drop=True)
    t=time.time(); mm=P.train_models(f2,p)
    for name in P.MODEL_ORDER:
        mv=mm['models'][name]['val']
        rowsC2.append(dict(Emisor=r['name'],Modelo=name,AUC_val=mv['ROC-AUC'],Exactitud=mv['Exactitud'],PredAlza=mv['Pred_Alza_%'],Ingenuo=mm['majority_acc_val'],TasaAlza=mm['base_rate_val'],n=len(f2)))
    print(s,'C ok',round(time.time()-t),flush=True)
R['C']=pd.DataFrame(rowsC); R['C2']=pd.DataFrame(rowsC2)
pickle.dump(R,open('R1.pkl','wb'))
