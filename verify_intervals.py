"""Recompute the paired batch intervals independently from stored predictions.
Run python verify_intervals.py --export to refresh the per-draw CSV in checks/.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

def check(data,export=False):
    table=pd.read_csv(data/'ensemble.csv')
    reference=pd.read_csv(data/'intervals.csv')
    ref=reference.set_index(['condition','comparison','endpoint'])
    g=table[(table.condition=='nominal')&(table.model=='CNN')].sort_values(['lot','id'])
    labels=g[['pulp','kernel']].values
    ids=g[['lot','id','pulp','kernel']].values
    lots=np.unique(g.lot)
    assert len(lots)==20 and len(g)==960
    idx=[np.where(g.lot.values==lot)[0] for lot in lots]
    assert all(len(r)==48 for r in idx)
    mult=np.random.default_rng(5747).multinomial(20,np.repeat(1/20,20),size=2000)
    out=pd.DataFrame(mult,columns=['n_lot_'+str(x) for x in lots])
    out.insert(0,'replicate',np.arange(1,len(mult)+1))
    # Use explicitly repeated observations and the public scikit-learn API.
    # This checks the vectorised implementation used to generate intervals.csv.
    pick=[np.concatenate([idx[j] for j in np.repeat(np.arange(20),r)]) for r in mult]
    for condition in ('nominal','reduced'):
        arrays={}
        for name in ('CNN','Hybrid'):
            model=table[(table.condition==condition)&(table.model==name)].sort_values(['lot','id'])
            np.testing.assert_array_equal(model[['lot','id','pulp','kernel']].values,ids)
            sc=model[['score_pulp','score_kernel']].values
            tmp=np.array([average_precision_score(labels[ix],sc[ix],average=None) for ix in pick])
            arrays[name]=np.c_[tmp,tmp.mean(axis=1)]
        arrays['Hybrid minus CNN']=arrays['Hybrid']-arrays['CNN']
        for name,scores in arrays.items():
            for k,target in enumerate(('pulp','kernel','mean')):
                quant=np.quantile(scores[:,k],[0.025,0.975])
                expected=ref.loc[(condition,name,target),['lo','hi']].values.astype(float)
                np.testing.assert_allclose(quant,expected,rtol=0,atol=1.e-12)
                out[condition+'_'+name.replace(' ','_')+'_'+target]=scores[:,k]
                print(condition,name,target,quant)
    if export:
        folder=data.parent/'checks'
        folder.mkdir(exist_ok=True)
        out.to_csv(folder/'bootstrap_draws.csv',index=False)
    print('Passed all 18 confidence intervals for CNN, Hybrid and their paired contrast.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'data')
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args()
    check(args.data,args.export)
