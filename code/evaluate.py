"""Paired, lot-resampled evaluation of saved predictions. Positive class is the imposed perturbation."""
from train import D,SEEDS,threshold
import pandas as pd
import numpy as np
from sklearn.metrics import (average_precision_score,roc_auc_score,brier_score_loss,
     confusion_matrix,precision_score,recall_score,f1_score)
pred=pd.read_csv(D/'predictions.csv')
m=pd.read_csv(D/'manifest.csv')
models=['Handcrafted','Shallow','CNN','Intensity','Geometry','Global','Hybrid']
labels=['pulp','kernel'];conds=['nominal','reduced']
def ap(y,s):return average_precision_score(y,s)
def map2(y,s):return np.mean([ap(u,v) for u,v in zip(y.T,s.T)])
def get(cond):
    return m[(m.split=='test')&(m.condition==cond)].reset_index(drop=True)
test=get('nominal')
n=len(test)
y=test[labels].to_numpy()
assert (test.id==get('reduced').id).all() and test.id.nunique()==n
assert m.groupby('lot').split.nunique().max()==1 and m.groupby('id').split.nunique().max()==1
assert np.array_equal(y,get('reduced')[labels].values)
assert all(len(g)==(1 if mod=='Handcrafted' else 3) for (mod,_,_),g in pred.groupby(['model','condition','id']))
S={};B={};individual=[];summary=[];label_rows=[];ens=[]
for model in models:
    use=pred[pred.model==model]
    avg=use.groupby(['id','condition'])[['p_pulp','p_kernel']].mean()
    val=m[m.split=='validation']
    v=avg.loc[pd.MultiIndex.from_frame(val[['id','condition']])].values
    t=np.array([threshold(a,b) for a,b in zip(val[labels].values.T,v.T)])
    for c in conds:
        g=get(c)
        q=avg.loc[pd.MultiIndex.from_frame(g[['id','condition']])].values
        flag=(q>=t).astype(int)
        S[model,c]=q;B[model,c]=flag
        for idx,item in enumerate(g.itertuples()):
            ens.append([item.id,item.lot,c,model,*y[idx],*q[idx],*t,*flag[idx]])
        for seed,df in use[(use.condition==c)&(use.split=='test')].groupby('seed'):
            prob=df.set_index('id').loc[g.id,['p_pulp','p_kernel']].values
            individual.append([model,c,seed,map2(y,prob),ap(y[:,0],prob[:,0]),ap(y[:,1],prob[:,1])])
        res=[]
        for j,name in enumerate(labels):
            a=y[:,j];b=flag[:,j];p=q[:,j]
            tn,fp,fn,tp=confusion_matrix(a,b,labels=[0,1]).ravel()
            met=[ap(a,p),roc_auc_score(a,p),brier_score_loss(a,p),precision_score(a,b,zero_division=0),recall_score(a,b),tn/(tn+fp),f1_score(a,b)]
            label_rows.append([model,c,name,t[j],tn,fp,fn,tp,*met]);res.append(met)
        pos=y.sum(1)>0;referred=flag.sum(1)>0
        summary.append([model,c,*np.mean(res,axis=0),np.all(y==flag,axis=1).mean(),sum(pos&~referred),sum(~pos&referred),sum((y.sum(1)==2)&(flag.sum(1)==2)),sum((y.sum(1)==1)&(flag.sum(1)==1)&(flag!=y).all(1))])
def save(filename,rows,col):
    a=pd.DataFrame(rows,columns=col.split());a.to_csv(D/(filename+'.csv'),index=False);return a
metrics='AP AUROC Brier precision sensitivity specificity F1'
s=save('summary',summary,'model condition '+metrics+' exact missed_any false_referrals both_detected wrong_single')
l=save('by_target',label_rows,'model condition target threshold TN FP FN TP '+metrics)
u=save('by_seed',individual,'model condition seed mAP AP_pulp AP_kernel')
save('ensemble',ens,'id lot condition model pulp kernel score_pulp score_kernel cut_pulp cut_kernel flag_pulp flag_kernel')
counts=m[m.condition=='nominal'].groupby(['split','pulp','kernel']).size().unstack(['pulp','kernel'])
counts.to_csv(D/'counts.csv')
print(counts);print(s.round(4).to_string(index=False));print(l[l.model.isin(['CNN','Hybrid','Handcrafted'])].round(4).to_string(index=False));print(u[u.model.isin(['CNN','Hybrid'])].round(4).to_string(index=False))
# Whole test-lot nonparametric bootstrap with the same draw for every score vector.
lots,index=np.unique(test.lot,return_inverse=True)
draw=np.random.default_rng(5747).multinomial(len(lots),np.ones(len(lots))/len(lots),size=2000)
w=draw[:,index].astype('float64')
def boot_ap(a,p):
    ix=np.argsort(-p,kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(p[ix])),n-1]
    ww=w[:,ix]
    pn=(ww*a[ix]).cumsum(1)[:,ends];alln=ww.cumsum(1)[:,ends]
    return np.sum((pn/np.maximum(alln,1))*np.diff(pn,axis=1,prepend=0),axis=1)/pn[:,-1]
boot={};ci=[]
for c in conds:
    for mod in models:
        q=S[mod,c]
        r=np.column_stack([boot_ap(y[:,j],q[:,j]) for j in range(2)])
        boot[mod,c]=np.c_[r,r.mean(1)]
        b=np.array([ap(y[:,0],q[:,0]),ap(y[:,1],q[:,1]),map2(y,q)])
        test_weights=w[0].astype(int);ii=np.repeat(np.arange(n),test_weights)
        np.testing.assert_allclose(boot[mod,c][0,2],map2(y[ii],q[ii]),rtol=1e-10)
        for j,what in enumerate(labels+['mean']):
            ci.append([mod,c,what,b[j],*np.quantile(boot[mod,c][:,j],[.025,.975])])
    for ref in models[:-1]:
        d=boot['Hybrid',c]-boot[ref,c]
        q=S['Hybrid',c];v=S[ref,c]
        for j,what in enumerate(labels+['mean']):
            diff=map2(y,q)-map2(y,v) if j==2 else ap(y[:,j],q[:,j])-ap(y[:,j],v[:,j])
            ci.append(['Hybrid minus '+ref,c,what,diff,*np.quantile(d[:,j],[.025,.975])])
for mod in models:
    diff=map2(y,S[mod,'reduced'])-map2(y,S[mod,'nominal'])
    ci.append([mod,'reduced minus nominal','mean',diff,*np.quantile((boot[mod,'reduced']-boot[mod,'nominal'])[:,2],[.025,.975])])
tab=save('intervals',ci,'comparison condition endpoint estimate lo hi')
print(tab[(tab.endpoint=='mean')|tab.comparison.isin(['Hybrid minus CNN'])].round(5).to_string(index=False))
ranges=[]
for j,name in enumerate(labels):
    amp=test[name+'_amplitude_draw'].values
    for c in conds:
        cut=[.055,.15,.245] if j==0 else [.085,.2025,.32]
        for a,b in zip(cut,cut[1:]):
            z=(y[:,j]==1)&(amp>=a)&(amp<b)
            ranges.append([name,c,a,b,sum(z),*[sum(B[mod,c][z,j]) for mod in ['CNN','Hybrid']]])
print(save('amplitudes',ranges,'target condition low high positives cnn_tp hybrid_tp').to_string(index=False))
