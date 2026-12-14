import pipeline as P, pickle, numpy as np, pandas as pd, torch, torch.nn as nn, time
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
torch.set_num_threads(2)
base=pickle.load(open('base.pkl','rb')); p=P.Params()
W=20
def seq_signals(feat):
    A=feat[P.FINAL_FEATURES].values.astype(np.float32); n=len(A)
    pad=np.vstack([np.zeros((W-1,A.shape[1]),np.float32),A])
    return np.stack([pad[i:i+W] for i in range(n)])          # n x W x 12
def seq_candles(feat):
    c=feat['Close'].values; n=len(c)
    M=np.stack([(feat[col].values/c - 0) for col in ['Open','High','Low','Close']],1).astype(np.float32)
    out=np.zeros((n,W,4),np.float32)
    for i in range(n):
        lo=max(0,i-W+1); blk=feat[['Open','High','Low','Close']].values[lo:i+1]/c[i]*100-100
        out[i,W-len(blk):]=blk
    return out
class RNN(nn.Module):
    def __init__(s,cell,d,h=32):
        super().__init__(); s.r=(nn.LSTM if cell=='LSTM' else nn.GRU)(d,h,batch_first=True); s.dp=nn.Dropout(0.2); s.o=nn.Linear(h,1)
    def forward(s,x):
        y,_=s.r(x); return s.o(s.dp(y[:,-1])).squeeze(-1)
class CNN(nn.Module):
    def __init__(s,d):
        super().__init__()
        s.c=nn.Sequential(nn.Conv1d(d,16,3,padding=1),nn.ReLU(),nn.Conv1d(16,16,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
        s.dp=nn.Dropout(0.2); s.o=nn.Linear(16,1)
    def forward(s,x): return s.o(s.dp(s.c(x.transpose(1,2)).squeeze(-1))).squeeze(-1)
def fit_predict(kind,X,y,tr,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    iv=int(tr*0.85)
    mu=X[:iv].reshape(-1,X.shape[2]).mean(0); sd=X[:iv].reshape(-1,X.shape[2]).std(0)+1e-6
    Xs=torch.tensor((X-mu)/sd); yt=torch.tensor(y,dtype=torch.float32)
    m=CNN(X.shape[2]) if kind=='CNN' else RNN(kind,X.shape[2])
    opt=torch.optim.Adam(m.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
    best=(-1,None); bad=0; g=torch.Generator().manual_seed(seed)
    for ep in range(60):
        m.train(); perm=torch.randperm(iv,generator=g)
        for k in range(0,iv,64):
            b=perm[k:k+64]; opt.zero_grad(); l=lf(m(Xs[b]),yt[b]); l.backward(); opt.step()
        m.eval()
        with torch.no_grad(): pv=torch.sigmoid(m(Xs[iv:tr])).numpy()
        a=roc_auc_score(y[iv:tr],pv)
        if a>best[0]: best=(a,{k:v.clone() for k,v in m.state_dict().items()},ep); bad=0
        else:
            bad+=1
            if bad>=8: break
    m.load_state_dict(best[1]); m.eval()
    with torch.no_grad(): return torch.sigmoid(m(Xs)).numpy(), best[2]
rows=[]; probs={}
for s,r in base.items():
    feat=r['feat']; tr,te,n=r['models']['split']; y=feat['Target_Up'].values
    Xsig=seq_signals(feat); Xc=seq_candles(feat)
    for kind,X in [('LSTM',Xsig),('GRU',Xsig),('CNN',Xc)]:
        t=time.time(); ps=[];eps=[]
        for seed in [42,43,44]:
            pr,ep=fit_predict(kind,X,y,tr,seed); ps.append(pr); eps.append(ep)
        pr=np.mean(ps,0); probs[(s,kind)]=pr
        res=dict(Emisor=r['name'],Modelo=kind+' (red real)')
        for nm,sl in [('train',slice(0,tr)),('test',slice(tr,te)),('val',slice(te,n))]:
            pred=(pr[sl]>=0.5).astype(int)
            res[f'AUC_{nm}']=roc_auc_score(y[sl],pr[sl]); res[f'Acc_{nm}']=accuracy_score(y[sl],pred)
            if nm=='val': res['F1_val']=f1_score(y[sl],pred,zero_division=0); res['PredAlza_val']=pred.mean()*100
        res['epocas']=np.mean(eps)+1
        val=feat.iloc[te:n].reset_index(drop=True); pred=(pr[te:n]>=0.5).astype(int)
        rr,trades=P.strategy_returns(pred,val,p); rm=P.risk_metrics(rr,p,trades); res['Retorno']=rm['Retorno']; res['MDD']=rm['MDD']; res['Sharpe']=rm['Sharpe']; res['Trades']=trades
        rows.append(res); print(res, round(time.time()-t),'s',flush=True)
pickle.dump({'DL':pd.DataFrame(rows),'probs':probs},open('R3.pkl','wb'))
