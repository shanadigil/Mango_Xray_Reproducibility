"""Exploratory correspondence control. Reload every deep encoder, check the probabilities and permute only the descriptor contribution."""
from train import D,SEEDS,encode,ap,StandardScaler,LogisticRegression,expit
import numpy as np
import pandas as pd
a=np.load(D/'projections.npz');x=a['x'][...,None];y=a['y'];h=a['h']
m=pd.read_csv(D/'manifest.csv');nt=(m.split=='train').sum()
tune=pd.read_csv(D/'tuning.csv');pr=pd.read_csv(D/'predictions.csv')
def scale(z):
    return StandardScaler().fit(z[:nt]).transform(z)/np.sqrt(z.shape[1])
arch=[(5,8,False),(3,16,False),(3,24,False),(3,32,False)]
A=[];B=[]
for seed in SEEDS:
    saved=np.load(D/f'deep_{seed}.npz')
    z=scale(encode(x,[saved[f'arr_{i}'] for i in range(6)],arch))
    X=np.c_[z,scale(h)];V=[];W=[]
    for j in range(2):
        C=tune[(tune.model=='Hybrid')&(tune.seed==seed)&(tune.target==j)].C.iloc[0]
        reg=LogisticRegression(C=C,tol=1e-7,max_iter=1200).fit(X[:nt],y[:nt,j])
        V.append(X[:,:512]@reg.coef_[0,:512]+reg.intercept_[0])
        W.append(X[:,512:]@reg.coef_[0,512:])
    A.append(np.array(V).T);B.append(np.array(W).T)
    prob=pr[(pr.model=='Hybrid')&(pr.seed==seed)][['p_pulp','p_kernel']].values
    np.testing.assert_allclose(expit(A[-1]+B[-1])[nt:],prob,atol=1.e-6)
A=np.array(A);B=np.array(B)
idx=np.flatnonzero((m.split=='test')&(m.condition=='nominal'))
alt=np.flatnonzero((m.split=='test')&(m.condition=='reduced'))
assert np.array_equal(m.id.values[idx],m.id.values[alt])
rng=np.random.default_rng(83116);rows=[]
for b in range(101):
    order=np.arange(len(idx)) if b==0 else np.concatenate([rng.permutation(t) for t in np.arange(len(idx)).reshape(20,48)])
    assert np.array_equal(m.lot.values[idx],m.lot.values[idx[order]])
    for key,t in [('nominal',idx),('reduced',alt)]:
        q=expit(A[:,t]+B[:,t[order]]).mean(0)
        vals=[ap(y[t,j],q[:,j]) for j in range(2)]
        rows.append([key,b,*vals,np.mean(vals)])
o=pd.DataFrame(rows,columns=['condition','permutation','pulp','kernel','mean_AP'])
o.to_csv(D/'correspondence.csv',index=False)
print(o.head(2));print(o[o.permutation>0].groupby('condition')[['pulp','kernel','mean_AP']].agg(['mean','std','min','max']).to_string())
print('Three encoder checkpoints reproduced the fitted hybrid scores.')
