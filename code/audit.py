"""Read-only verification of the archived tables from per-object predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

D = Path(__file__).resolve().parents[1] / 'data'
def read(name):
    return pd.read_csv(D / (name + '.csv'))

m = read('manifest')
assert len(m) == 3840 and m.id.nunique() == 2880
assert m.groupby('lot').split.nunique().max() == 1
assert m.groupby('id').split.nunique().max() == 1
assert m.groupby('split').id.nunique().to_dict() == dict(train=1536, validation=384, test=960)
assert not m.duplicated(['id','condition']).any()
assert m.query('condition=="reduced"').split.eq('test').all()
assert m.groupby('id')[['pulp','kernel']].nunique().values.max() == 1
e = read('ensemble')
s = read('summary')
assert len(e)==13440 and len(s)==14
assert e.groupby('model')[['cut_pulp','cut_kernel']].nunique().values.max()==1
for row in s.itertuples():
    d = e[(e.model==row.model) & (e.condition==row.condition)].sort_values('id')
    a = m[(m.split=='test') & (m.condition==row.condition)].sort_values('id')
    assert len(d) == 960
    cols = ['id','lot','pulp','kernel']
    np.testing.assert_array_equal(a[cols].values, d[cols].values)
    y = d[['pulp','kernel']].to_numpy()
    score = d[['score_pulp','score_kernel']].to_numpy()
    cut = d[['cut_pulp','cut_kernel']].to_numpy()
    pred = d[['flag_pulp','flag_kernel']].to_numpy()
    np.testing.assert_array_equal(pred, score>=cut)
    np.testing.assert_allclose([average_precision_score(y,score),roc_auc_score(y,score),
        np.mean((score-y)**2),f1_score(y,pred,average='macro'),(pred==y).all(axis=1).mean()],
        [row.AP,row.AUROC,row.Brier,row.F1,row.exact],rtol=1e-10)
    assert row.missed_any == np.sum(y.any(axis=1) & ~pred.any(axis=1))
    assert row.false_referrals == np.sum(~y.any(axis=1) & pred.any(axis=1))
    if row.model=='Hybrid' and row.condition=='nominal':
        joint=np.zeros((4,4),dtype=int)
        np.add.at(joint,(y@[1,2],pred@[1,2]),1)
        np.testing.assert_array_equal(joint,[[404,72,11,0],[102,147,2,2],[47,11,62,26],[12,28,14,20]])
        print('Table 7, row and column order: neither / P only / K only / both')
        print(joint)
print('Split checks and per-object calculations passed for all 14 model-condition pairs.')
print(s[['model','condition','AP','F1','exact','missed_any','false_referrals']].round(4).to_string(index=False))
