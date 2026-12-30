"""Check the archived manifests, logged metrics, fitted checkpoints and seed summary."""
import hashlib,json,csv
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

HERE=Path(__file__).resolve().parent
D=HERE/'data'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def load(file):
    return json.loads(file.read_text())
def main():
    a=HERE/'logs'
    b=HERE/'repeat_logs'
    ha=load(a/'outputs.json')
    hb=load(b/'outputs.json')
    old=load(HERE/'checks'/'original_csv_sha256.json')
    assert len(old)==11 and all(ha[name]==value for name,value in old.items())
    assert len(ha)==38 and ha==hb
    assert sum(name.endswith('.csv') for name in ha)==17
    assert {f.name:digest(f) for f in D.iterdir() if f.is_file() and f.suffix in ('.csv','.npz')}==ha
    print('Matched 17 CSV files, 20 encoder checkpoints and one projection archive across both recorded runs.')
    print('All 11 original CSV files retained their original SHA-256 values.')
    for path in (a,b):
        env=load(path/'environment.json')
        for key,value in env['source_sha256'].items():
            assert digest(HERE/key)==value, key
        stages=[json.loads(s) for s in (path/'stages.jsonl').read_text().splitlines()]
        assert len(stages)==8 and all(s['exit_code']==0 for s in stages)
        print(path.name,'stage times in seconds:',{s['stage']:round(s['elapsed_s'],3) for s in stages})
        print('Total recorded stage time in seconds:',round(sum(s['elapsed_s'] for s in stages),3))
    paths=sorted((a/'epochs').glob('*.csv'))
    assert len(paths)==20
    for p in paths:
        r=pd.read_csv(p)
        q=pd.read_csv(b/'epochs'/p.name)
        assert r.shape[0]==40 and list(r.epoch)==list(range(1,41))
        assert r.elapsed_seconds.is_monotonic_increasing and q.elapsed_seconds.is_monotonic_increasing
        assert np.isfinite(r.training_BCE).all() and r.training_BCE.gt(0).all()
        assert r.validation_mAP.between(0,1).all()
        assert r.drop(columns='elapsed_seconds').equals(q.drop(columns='elapsed_seconds'))
        par=np.load(D/(p.stem+'.npz'))
        np.testing.assert_allclose(par['validation_AP'],r.validation_mAP,atol=1e-14,rtol=0)
        assert int(par['epoch'])==np.argmax(r.validation_mAP)+1==r.best_epoch_so_far.iloc[-1]
    print('Matched 800 training and validation metric records. Wall times are allowed to differ.')
    stats=pd.read_csv(D/'seed_statistics.csv')
    pairs=pd.read_csv(D/'paired_mAP.csv')
    for cond in ['nominal','reduced']:
        dat=pairs[pairs.condition==cond]
        assert dat.seed.to_list()==[13,37,73,101,103,107,109,113,127,131]
        delta=(dat.Hybrid-dat.CNN).values
        s=stats[(stats.metric=='mAP')&(stats.condition==cond)&(stats.n==10)&(stats.model=='Hybrid minus CNN')].iloc[0]
        lo,hi=t.interval(.95,df=9,loc=delta.mean(),scale=delta.std(ddof=1)/np.sqrt(10))
        np.testing.assert_allclose([delta.mean(),delta.std(ddof=1),delta.var(ddof=1),lo,hi],
            s[['mean','sd','variance','t_low','t_high']].to_numpy(dtype=float),rtol=0,atol=1e-12)
        print(cond,'mean paired gain',delta.mean(),'SD',delta.std(ddof=1),'95% t interval',lo,hi)
    print('All recorded-run checks passed.')
if __name__=='__main__':main()
