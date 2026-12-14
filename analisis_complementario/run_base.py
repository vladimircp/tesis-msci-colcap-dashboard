import pipeline as P, pickle, time, sys
raw=P.load_raw('acciones.xlsx')
out={}
for s in P.THESIS_ASSETS:
    t=time.time(); r=P.run_asset(raw,s,P.Params()); 
    for k in ['clean']: r.pop(k)
    out[s]=r; print(s, round(time.time()-t,1),'s', flush=True)
    for k,v in r['models']['models'].items(): print('  ',k, {x: round(v[x]['ROC-AUC'],3) for x in ['train','test','val']}, 'acc',round(v['val']['Exactitud'],4), 'alza%',round(v['val']['Pred_Alza_%'],1))
pickle.dump(out,open('base.pkl','wb'))
