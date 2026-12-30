"""Training variability conditional on one fixed data set and split."""
from train import D, SEEDS, ADDITIONAL_SEEDS, LOGS, threshold
import pandas as pd
import numpy as np
from scipy.stats import t
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

seeds = SEEDS+ADDITIONAL_SEEDS
models = ['Shallow','CNN','Intensity','Geometry','Global','Hybrid']
m = pd.read_csv(D/'manifest.csv')
p = pd.concat([pd.read_csv(D/f) for f in ('predictions.csv','extra_predictions.csv')])
p = p[p.model!='Handcrafted']
assert set(p.seed)==set(seeds) and set(p.model)==set(models)
assert not p.duplicated(['id','condition','model','seed']).any()
records=[]
for s in seeds:
    for arch in ['deep','shallow']:
        z=np.load(D/f'{arch}_{s}.npz')
        hist=pd.read_csv(LOGS/f'{arch}_{s}.csv')
        assert len(hist)==40 and int(z['epoch'])==1+hist.validation_mAP.values.argmax()
        np.testing.assert_allclose(hist.validation_mAP,z['validation_AP'],rtol=1e-12)
        records.append([s,arch,int(z['epoch']),float(z['validation_AP'].max())])
pd.DataFrame(records,columns=['seed','architecture','best_epoch','best_validation_mAP']).to_csv(D/'checkpoints.csv',index=False)
rows=[]
for (mod,seed), block in p.groupby(['model','seed']):
    valid=block[block.split=='validation']
    assert len(valid)==384
    th=[threshold(valid[k].values,valid['p_'+k].values) for k in ('pulp','kernel')]
    np.testing.assert_allclose(block[['t_pulp','t_kernel']].values, np.tile(th,(len(block),1)),atol=1e-12)
    for cond in ('nominal','reduced'):
        a=block[(block.split=='test')&(block.condition==cond)].sort_values('id')
        b=m[(m.split=='test')&(m.condition==cond)].sort_values('id')
        cols=['id','lot','pulp','kernel']
        np.testing.assert_array_equal(a[cols].values,b[cols].values)
        y=a[['pulp','kernel']].values
        prob=a[['p_pulp','p_kernel']].values
        flag=prob>=th
        ap=average_precision_score(y,prob,average=None)
        rows.append([mod,cond,seed,ap.mean(),*ap,roc_auc_score(y,prob),f1_score(y,flag,average='macro'),np.mean((prob-y)**2),(flag==y).all(1).mean()])
metrics=['mAP','AP_pulp','AP_kernel','AUROC','macro_F1','Brier','exact']
per=pd.DataFrame(rows,columns=['model','condition','seed']+metrics)
assert len(per)==len(seeds)*len(models)*2
per.to_csv(D/'seed_scores.csv',index=False)
# Compare nominal and reduced AP with the original evaluation path.
old=pd.read_csv(D/'by_seed.csv')
match=per.merge(old,on=['model','condition','seed'],suffixes=('','_primary'))
assert len(match)==36
for key in metrics[:3]:np.testing.assert_allclose(match[key],match[key+'_primary'],rtol=1e-12)

def stats(values):
    a=np.array(values,dtype='float64')
    sd=a.std(ddof=1)
    w=t.ppf(0.975,len(a)-1)*sd/np.sqrt(len(a))
    return [len(a),a.mean(),sd,sd**2,a.min(),a.max(),a.mean()-w,a.mean()+w]
rows=[]
for cond in ['nominal','reduced']:
    for keys in [SEEDS,ADDITIONAL_SEEDS,seeds]:
        subset=per[(per.condition==cond)&per.seed.isin(keys)]
        for metric in metrics:
            mat=subset.pivot(index='seed',columns='model',values=metric).loc[list(keys)]
            for mod in models:
                rows.append([cond,metric,mod,*stats(mat[mod])])
            for mod in ['CNN','Shallow','Intensity','Geometry','Global']:
                diff=mat.Hybrid-mat[mod]
                rows.append([cond,metric,'Hybrid minus '+mod,*stats(diff)])
table=pd.DataFrame(rows,columns=['condition','metric','model','n','mean','sd','variance','minimum','maximum','t_low','t_high'])
table.to_csv(D/'seed_statistics.csv',index=False)
d=per.pivot(index=['condition','seed'],columns='model',values='mAP')
d['Hybrid_minus_CNN']=d.Hybrid-d.CNN
d.to_csv(D/'paired_mAP.csv')
print(d.round(6).to_string())
print(table[(table.metric=='mAP')&table.model.isin(['CNN','Hybrid','Hybrid minus CNN'])].round(7).to_string(index=False))
print('All checkpoint, threshold and primary single-seed AP checks passed.')
