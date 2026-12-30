"""Recreate all numerical plots using saved predictions and projection data."""
from phantoms import D,lot
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve
from pathlib import Path
figs=D.parent/'figs';figs.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#20313A','axes.titleweight':'bold','axes.titlesize':10.2,'axes.linewidth':.8,'axes.edgecolor':'#5B6B77','text.color':'#142B37','xtick.color':'#273E4B','ytick.color':'#273E4B','legend.frameon':False,'pdf.fonttype':42})
blue='#174A79';orange='#B14B16';teal='#037560';gray='#5F6874'
def save(f,k):
    f.savefig(figs/(k+'.png'),dpi=330,bbox_inches='tight',pad_inches=.045,facecolor='white')
    f.savefig(figs/(k+'.pdf'),bbox_inches='tight',pad_inches=.045,facecolor='white')
    plt.close(f)
m=pd.read_csv(D/'manifest.csv')
data=np.load(D/'projections.npz')
F=lot(40,True); fig,axs=plt.subplots(3,4,figsize=(7.2,4.94),gridspec_kw={'wspace':.02,'hspace':.055})
for c,(j,ttl) in enumerate([(3,'Neither'),(0,'Pulp only'),(2,'Kernel only'),(1,'Both')]):
    a=m.index[(m.lot==40)&(m.id==f'L40F{j:02d}')]
    for r in (0,1):
        axs[r,c].imshow(data['x'][a[r]],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
    # show exact simulated supports (not model outputs)
    support=np.zeros((64,64))
    support[F[j][0]>0]=1;support[F[j][1]>0]=2
    from matplotlib.colors import ListedColormap
    ax=axs[2,c];ax.imshow(support,cmap=ListedColormap(['#F0F3F5',blue,orange]),vmin=0,vmax=2,interpolation='nearest')
    ax.contour(data['x'][a[0]]>.02,levels=[.5],colors=['#7A8891'],linewidths=.7)
    axs[0,c].set_title(ttl,pad=5)
    for r in range(3):
        ax=axs[r,c];ax.set_xticks([]);ax.set_yticks([]);ax.spines[:].set_visible(False)
for i,n in enumerate(['Nominal','Quarter count','Imposed fields']):axs[i,0].set_ylabel(n,fontsize=10,labelpad=7)
save(fig,'fig1_projections')
ens=pd.read_csv(D/'ensemble.csv')
fig,axes=plt.subplots(1,2,figsize=(7.55,3.55),sharey=True)
for j,ax in enumerate(axes):
    t=['pulp','kernel'][j]
    for model,label,c,ls in [('Handcrafted','Handcrafted',gray,':'),('CNN','CNN alone',orange,'--'),('Hybrid','Full hybrid',blue,'-')]:
        g=ens[(ens.model==model)&(ens.condition=='nominal')]
        p,r,th=precision_recall_curve(g[t],g['score_'+t])
        ax.step(r,p,where='post',label=label,ls=ls,color=c,lw=1.35)
        if model!='Handcrafted':
            a=g[t];b=g['flag_'+t]
            ax.scatter([(a*b).sum()/a.sum()],[(a*b).sum()/b.sum()],s=34,c=c,edgecolors='white',linewidth=.75,zorder=8)
    ax.axhline(g[t].mean(),lw=.9,color='#7B8F9D',dashes=[7,3,1,3])
    ax.set(xlabel='Recall',title=['(a)  Pulp pattern','(b)  Kernel pattern'][j],xlim=(0,1.005),ylim=(0,1.03))
    ax.set_axisbelow(True);ax.grid(color='#DFE6EA',linewidth=.5)
    if j==0:ax.set_ylabel('Precision')
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles+[Line2D([0],[0],lw=.9,color='#7B8F9D',dashes=[7,3,1,3])],labels+['Prevalence'],loc='lower center',ncol=4,fontsize=9.5,bbox_to_anchor=(.5,-.045))
fig.subplots_adjust(bottom=.21,wspace=.1,left=.097,right=.995,top=.91)
save(fig,'fig3_precision_recall')
ci=pd.read_csv(D/'intervals.csv')
fig,ax=plt.subplots(figsize=(7.55,3.4))
items=[('CNN','pulp','Pulp AP'),('CNN','kernel','Kernel AP'),('CNN','mean','Mean AP'),('Global','mean','vs global'),('Intensity','mean','vs intensity'),('Geometry','mean','vs geometry')]
ys=[5.3,4.3,3.3,1.85,.85,-.15]
for z,(ref,ep,name) in zip(ys,items):
    for c,lab,off,mark,cc in [('nominal','Nominal count',.14,'o',blue),('reduced','Quarter count',-.14,'s',orange)]:
        s=ci[(ci.comparison=='Hybrid minus '+ref)&(ci.endpoint==ep)&(ci.condition==c)].iloc[0]
        ax.errorbar(s.estimate,z+off,xerr=[[s.estimate-s.lo],[s.hi-s.estimate]],capsize=2.4,lw=1.4,color=cc,marker=mark,markersize=5,label=lab if z==ys[0] else None)
ax.set_yticks(ys,[a[2] for a in items]);ax.axvline(0,color='#445461',lw=1);ax.axhline(2.55,color='#B5C1C9',lw=.85);ax.grid(axis='x',color='#DEE5E9',lw=.55)
ax.set(xlim=(-.03,.24),ylim=(-.65,5.85),xlabel='Average precision difference (full hybrid minus comparator)')
ax.set_xticks([-.02,0,.04,.08,.12,.16,.20,.24]);ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'));ax.legend(loc='lower right',fontsize=9.5)
ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=7)
fig.subplots_adjust(bottom=.19,left=.18,right=.976,top=.98)
save(fig,'fig4_differences')
fig,axes=plt.subplots(1,2,figsize=(7.35,3.25),sharex=True)
sumtab=pd.read_csv(D/'summary.csv')
for i,(field,title,total) in enumerate([('missed_any','(a)  Missed affected cases',473),('false_referrals','(b)  False referrals',487)]):
    ax=axes[i]
    for y,mod in enumerate(['Hybrid','CNN','Shallow']):
        vals=sumtab[sumtab.model==mod][field].to_numpy()
        for s,c,d in [(0,blue,.15),(1,orange,-.15)]:
            a=vals[s]
            ax.barh(y+d,100*a/total,height=.26,color=c)
            ax.text(100*a/total+1.3,y+d,str(a),va='center',fontsize=9.1)
    ax.set(yticks=[0,1,2],yticklabels=['Hybrid','CNN','Shallow'],xlim=(0,100),ylim=(-.5,2.5),xlabel='Share of group (%)',title=title)
    ax.set_axisbelow(True);ax.xaxis.grid(color='#DFE6EA',lw=.6);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
from matplotlib.patches import Patch
fig.legend([Patch(color=blue),Patch(color=orange)],['Nominal count','Quarter count'],ncol=2,loc='lower center',bbox_to_anchor=(.5,-.035))
fig.subplots_adjust(bottom=.23,top=.89,wspace=.34,left=.094,right=.98)
save(fig,'fig5_screening')
