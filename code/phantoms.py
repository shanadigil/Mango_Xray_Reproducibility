"""Two-compartment synthetic projections. All dimensions are illustrative."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
import scipy.ndimage as ndi
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
D=Path(__file__).resolve().parent.parent/'data'
D.mkdir(exist_ok=True)
Y,X=np.mgrid[-31.5:32,-31.5:32]
def cap(q):
    return np.sqrt(np.maximum(0,1-q))
def gp(rng,s):
    z=ndi.gaussian_filter(rng.normal(size=X.shape),s)
    return (z-z.mean())/z.std()
def features(im,mask,global_ref=False):
    dist=ndi.distance_transform_edt(mask)
    d=dist/dist.max()
    use=d>.05
    band=np.minimum(7,((d-.05)*8/.95).astype(int))
    r=np.zeros_like(im)
    for i in (range(1) if global_ref else range(8)):
        idx=use if global_ref else use&(band==i)
        if idx.any():
            v=im[idx]; diff=v-np.median(v)
            r[idx]=diff/max(.01,1.4826*np.median(np.abs(diff)))
    a=[];g=[]
    for zone in [use&(band<4),use&(band>=4)]:
        for sign in [-1,1]:
            v=np.maximum(0,sign*r)
            a.extend([v[zone].mean(),np.percentile(v[zone],95)])
            binary=zone&(v>2.5)
            lab,n=ndi.label(binary,structure=np.ones((3,3)))
            if n==0: g.extend([0.,0.,0.]);continue
            sel=lab==(1+np.bincount(lab.ravel())[1:].argmax())
            perim=sum(np.count_nonzero(np.diff(np.pad(sel,1),axis=ax)) for ax in [0,1])
            g.extend([binary.sum()/zone.sum(),sel.sum()/zone.sum(),4*np.pi*sel.sum()/perim**2])
    return np.array(a+g)
def make_image(a,mask,photons,blur,rng):
    # ideal flat field, blur on transmission and Poisson counts
    lam=photons*ndi.gaussian_filter(np.exp(-a),blur)
    obs=-np.log(np.maximum(rng.poisson(lam),1)/photons)
    lo,hi=np.percentile(obs[mask],[1,99])
    return np.where(mask,np.clip((obs-lo)/(hi-lo),0,1),0).astype('float32')
def lot(i,show_fields=False):
    gen=np.random.default_rng(39010+i)
    yx=gen.uniform(.69,.84); height=gen.uniform(1.18,1.62)
    grain=gen.uniform(.012,.033); width=gen.uniform(.16,.23)
    pf=gen.uniform(.29,.49);pk=gen.uniform(.16,.36)
    blur=gen.uniform(.48,.86); n0=gen.uniform(6500,11500)
    rows=[]
    for j in range(48):
        r=np.random.default_rng(104000+i*100+j)
        f=int(r.random()<pf);k=int(r.random()<pk)
        theta=r.uniform(-.58,.58);cs=np.cos(theta);sn=np.sin(theta)
        L=r.uniform(25,29)
        x=(X*cs+Y*sn)/L; y=(Y*cs-X*sn)/(L*(yx+r.normal(0,.022)))
        v=y/(1+.12*x)
        body=cap(x*x+v*v)
        mask=body>0
        cx,cy=r.uniform(-.07,.07,2)
        u=x-cx;w=v-cy
        st=cap((u/r.uniform(.4,.55))**2+(w/width)**2)
        a=height*body*(1+grain*gp(r,2.0)+.012*gp(r,.75))+r.uniform(.08,.22)*st
        # Generate nuisance draws irrespective of target to decouple random streams.
        phi=r.uniform(0,2*np.pi);rho=r.uniform(.38,.68)
        rx,ry=r.uniform(.12,.30,2)
        patch=cap(((x-rho*np.cos(phi))/rx)**2+((v-rho*np.sin(phi))/ry)**2+.16*gp(r,1.6))
        af=r.uniform(.055,.245)
        hole=cap(((u-r.uniform(-.23,.23))/r.uniform(.085,.19))**2+((w-r.uniform(-.055,.055))/r.uniform(.065,.15))**2)
        ak=r.uniform(.085,.32)
        a=np.maximum(0,a-f*af*patch*np.minimum(1,body*3)-k*ak*hole*np.minimum(1,st*3))
        a*=mask
        if show_fields:
            rows.append((f*af*patch*np.minimum(1,body*3),k*ak*hole*np.minimum(1,st*3)))
            continue
        split='train' if i<32 else 'validation' if i<40 else 'test'
        for tag,scale in [('nominal',1)]+([('reduced',.25)] if split=='test' else []):
            noise=np.random.default_rng(650000+i*100+j+(10000 if tag=='reduced' else 0))
            im=make_image(a,mask,n0*scale,blur,noise)
            rows.append(([f'L{i:02d}F{j:02d}',i,split,tag,f,k,af,ak,n0*scale,blur],im,features(im,mask),features(im,mask,True)))
    return rows
def main(workers=4):
    with ProcessPoolExecutor(max_workers=workers) as pool:rows=[item for ls in pool.map(lot,range(60)) for item in ls]
    m,im,h,g=zip(*rows)
    with open(D/'manifest.csv','w',newline='') as fp:
        wr=csv.writer(fp);wr.writerow(['id','lot','split','condition','pulp','kernel','pulp_amplitude_draw','kernel_amplitude_draw','mean_incident_count','blur_sd_px']);wr.writerows(m)
    np.savez_compressed(D/'projections.npz',x=np.stack(im),h=np.stack(h),g=np.stack(g),y=np.array([q[4:6] for q in m]),split=np.array([q[2] for q in m]),condition=np.array([q[3] for q in m]),lot=np.array([q[1] for q in m]))
    print('Generated',len(m),'projections. The manifest includes counterfactual amplitude draws, never passed to classifiers.')
if __name__=='__main__':main()
