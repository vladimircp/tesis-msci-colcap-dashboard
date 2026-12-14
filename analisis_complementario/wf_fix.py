import pipeline as P, pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.base import clone
base=pickle.load(open('base.pkl','rb')); p=P.Params(); R2=pickle.load(open('R2.pkl','rb'))
spaces=P.search_spaces(p.seed); s='PFBCOLOM.CL'; r=base[s]
feat=r['feat']; tr,te,n=r['models']['split']; y=feat['Target_Up'].values; X=feat[P.FINAL_FEATURES]
inputs={"LSTM Proxy":P.lagged_matrix(X,p.lstm_window),"GRU Proxy":P.lagged_matrix(X,p.gru_window),"CNN Proxy":P.candle_image(feat,p.cnn_window)}
cuts=list(range(tr,n,110)); 
if n-cuts[-1]<30: cuts=cuts[:-1]
cuts=cuts+[n]
F=R2['F']
for name in P.MODEL_ORDER:
    est0,_=spaces[name]; bp=r['models']['models'][name]['best_params']; Xm=inputs.get(name,X.values.astype(float)); probs=np.full(n,np.nan); fa=[]
    for a,b in zip(cuts[:-1],cuts[1:]):
        est=clone(est0).set_params(**bp); est.fit(Xm[:a],y[:a]); probs[a:b]=est.predict_proba(Xm[a:b])[:,1]; fa.append(roc_auc_score(y[a:b],probs[a:b]))
    i=F.index[(F.Emisor=='Bancolombia')&(F.Modelo==name)][0]
    F.loc[i,['AUC_wf_total','AUC_wf_val','AUC_fold_min','AUC_fold_max','n_folds']]=[roc_auc_score(y[tr:n],probs[tr:n]),roc_auc_score(y[te:n],probs[te:n]),min(fa),max(fa),len(fa)]
R2['F']=F; pickle.dump(R2,open('R2.pkl','wb')); print(F[F.Emisor=='Bancolombia'].round(3))
