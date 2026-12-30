"""CPU-only NumPy training, identical folds and pooled scores for all comparisons."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import csv,time,sys
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score as ap,precision_recall_curve
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent.parent/'data'
SEEDS=(13,37,73)
ADDITIONAL_SEEDS=(101,103,107,109,113,127,131)
LOGS=D.parent/'logs'/'epochs'
LOGS.mkdir(exist_ok=True,parents=True)
def windows(x,k):
    b,h,w,c=x.shape;p=k//2
    a=np.pad(x,((0,0),(p,p),(p,p),(0,0)))
    s=a.strides
    return np.lib.stride_tricks.as_strided(a,(b,h//2,w//2,k,k,c),(s[0],s[1]*2,s[2]*2,s[1],s[2],s[3]),writeable=False).reshape(-1,c*k*k)
def conv(x,W,k,pool):
    b,h,w,c=x.shape
    a=windows(x,k)
    z=(a@W).reshape(b,h//2*w//2,-1)
    z-=z.mean(1,keepdims=True)
    inv=1/np.sqrt((z*z).mean(1,keepdims=True)+1e-5)
    z*=inv
    g=np.maximum(.1*z,z).reshape(b,h//2,w//2,-1)
    if pool:g=g.reshape(b,h//4,2,w//4,2,-1).mean((2,4))
    return g,(a,W,z,inv,k,pool,x.shape)
def back(d,ctx,first):
    a,W,z,inv,k,pool,shape=ctx;b,h,w,c=shape
    if pool:d=d.reshape(b,h//4,w//4,-1).repeat(2,1).repeat(2,2)*.25
    d=d.reshape(z.shape)*np.where(z>0,np.float32(1.),np.float32(.1))
    dz=inv*(d-d.mean(1,keepdims=True)-z*(d*z).mean(1,keepdims=True))
    dz=dz.reshape(-1,W.shape[1]);dw=a.T@dz
    if first:return None,dw
    p=k//2;dst=np.zeros((b,h+2*p,w+2*p,c),dtype=W.dtype)
    patch=(dz@W.T).reshape(b,h//2,w//2,k,k,c)
    for i in range(k):
        for j in range(k):
            dst[:,i:i+h:2,j:j+w:2]+=patch[:,:,:,i,j]
    return dst[:,p:p+h,p:p+w],dw
def forward(x,params,arch):
    ctx=[]
    for W,(k,c,pool) in zip(params,arch):
        x,state=conv(x,W,k,pool);ctx.append(state)
    x=x.reshape(len(x),-1)
    return expit(x@params[-2]+params[-1]),x,ctx
def encode(x,P,arch):
    return np.vstack([forward(x[i:i+64],P,arch)[1] for i in range(0,len(x),64)])
def train(x,y,nt,nv,arch,seed,epochs=40):
    rng=np.random.default_rng(seed)
    P=[];cin=1;q=64
    for k,c,pool in arch:
        P.append(rng.normal(0,np.sqrt(2/(k*k*cin)),size=(k*k*cin,c)).astype(np.float32));cin=c;q//=4 if pool else 2
    P.extend([rng.normal(0,.02,size=(q*q*c,2)).astype(np.float32),np.zeros(2,'f')])
    M=[np.zeros_like(p) for p in P];V=[np.zeros_like(p) for p in P]
    hist=[];it=0;best=-1
    timer=time.perf_counter()
    tag='shallow' if len(arch)==2 else 'deep'
    logfile=LOGS/f'{tag}_{seed}.csv'
    with logfile.open('w', newline='') as lf:
        csv.writer(lf).writerow(['encoder','seed','epoch','training_BCE','validation_mAP','best_epoch_so_far','elapsed_seconds'])
    for epoch in range(1,epochs+1):
        losses=[]
        for idx in rng.permutation(nt).reshape(-1,48):
            it+=1
            prob,Z,ctx=forward(x[idx],P,arch)
            # Diagnostic only. Leave the original gradient computation unchanged.
            pp=np.clip(prob.astype(np.float64),1e-15,1-1e-15)
            losses.append(-np.mean(y[idx]*np.log(pp)+(1-y[idx])*np.log1p(-pp)))
            d=(prob-y[idx])/(2*len(idx))
            grads=[None]*len(P);grads[-2]=Z.T@d;grads[-1]=d.sum(axis=0)
            d=d@P[-2].T
            for j in reversed(range(len(ctx))):
                d,grads[j]=back(d,ctx[j],j==0)
            for i,g in enumerate(grads):
                M[i]*=.9;M[i]+=.1*g;V[i]*=.999;V[i]+=.001*g*g
                P[i]-=.001*(M[i]/(1-.9**it))/(np.sqrt(V[i]/(1-.999**it))+1e-8)
        pred=expit(encode(x[nt:nt+nv],P,arch)@P[-2]+P[-1])
        score=ap(y[nt:nt+nv],pred)
        hist.append(score)
        if score>best:best=score;B=[p.copy() for p in P];ep=epoch
        with logfile.open('a',newline='') as lf:
            csv.writer(lf).writerow([tag,seed,epoch,np.mean(losses),score,ep,round(time.perf_counter()-timer,6)])
    return encode(x,B,arch),hist,ep,B
def threshold(y,q):
    p,r,t=precision_recall_curve(y,q)
    f=2*p*r/np.maximum(p+r,1e-15)
    return t[f[:-1].argmax()]
def fit(run):
    name,seed=run
    data=np.load(D/'projections.npz')
    x=data['x'][...,None];y=data['y'].astype('f')
    nt=(data['split']=='train').sum();nv=(data['split']=='validation').sum();e=nt+nv
    h=data['h'];g=data['g']
    def scale(a):
        return StandardScaler().fit(a[:nt]).transform(a)/np.sqrt(a.shape[1])
    t0=time.time()
    if name=='manual':blocks={'Handcrafted':scale(h)}
    else:
        arch=[(5,6,True),(5,16,True)] if name=='shallow' else [(5,8,False),(3,16,False),(3,24,False),(3,32,False)]
        raw,hist,ep,params=train(x,y,nt,nv,arch,seed)
        np.savez_compressed(D/f'{name}_{seed}.npz',*params,validation_AP=hist,epoch=ep)
        out=scale(raw)
        print(name,seed,'best epoch',ep,'AP',max(hist), 'time',time.time()-t0,flush=True)
        if name=='shallow':blocks={'Shallow':out}
        else:blocks={'CNN':out,'Intensity':np.c_[out,scale(h[:,:8])],'Geometry':np.c_[out,scale(h[:,8:])],'Global':np.c_[out,scale(g)],'Hybrid':np.c_[out,scale(h)]}
    with open(D/'manifest.csv') as fp:manifest=list(csv.reader(fp))[1:]
    rows=[];tune=[]
    for method,X in blocks.items():
        X=X.astype(float);probs=[];ts=[]
        for j in [0,1]:
            scores=[];models=[]
            for C in [.1,1,10,100]:
                lr=LogisticRegression(C=C,tol=1e-7,max_iter=1200).fit(X[:nt],y[:nt,j])
                models.append(lr)
                scores.append(ap(y[nt:e,j],lr.predict_proba(X[nt:e])[:,1]))
            ix=int(np.argmax(scores));model=models[ix]
            q=model.predict_proba(X)[:,1]
            th=threshold(y[nt:e,j],q[nt:e])
            ts.append(th);probs.append(q)
            tune.append([method,seed,j,model.C,th,*scores])
        for i in range(nt,len(y)):
            rows.append(manifest[i][:6]+[method,seed,probs[0][i],probs[1][i],*ts])
    return rows,tune
def gradient_check():
    rng=np.random.default_rng(190)
    for pool in [False,True]:
        a=rng.normal(size=(2,8,8,2));w=rng.normal(size=(18,3))
        z,ctx=conv(a,w,3,pool)
        d=rng.normal(size=z.shape);dx,dw=back(d,ctx,False)
        for param,grad in [(a,dx),(w,dw)]:
            u=rng.normal(size=param.shape)
            val=param.copy();eps=1e-6
            param[:]=val+eps*u;hi=(conv(a,w,3,pool)[0]*d).sum()
            param[:]=val-eps*u;lo=(conv(a,w,3,pool)[0]*d).sum()
            param[:]=val
            np.testing.assert_allclose((hi-lo)/(2*eps),(grad*u).sum(),rtol=1e-5,atol=1e-6)
    print('Directional derivatives verified.',flush=True)
if __name__=='__main__':
    gradient_check()
    extra='--extra' in sys.argv
    seeds=ADDITIONAL_SEEDS if extra else SEEDS
    print('Encoder seeds', seeds, 'maximum workers', 6, flush=True)
    jobs=[(a,s) for a in ('deep','shallow') for s in seeds]
    if not extra: jobs += [('manual',0)]
    with ProcessPoolExecutor(max_workers=6) as pool: result=list(pool.map(fit,jobs))
    for j,fn,fields in [(0,'predictions','id lot split condition pulp kernel model seed p_pulp p_kernel t_pulp t_kernel'),(1,'tuning','model seed target C threshold AP_C01 AP_C1 AP_C10 AP_C100')]:
        if extra: fn='extra_'+fn
        with open(D/(fn+'.csv'),'w',newline='') as fp:
            wr=csv.writer(fp);wr.writerow(fields.split())
            for item in result: wr.writerows(item[j])
