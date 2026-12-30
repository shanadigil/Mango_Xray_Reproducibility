"""Supplementary figure S1. Only logged training and validation measures are used."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parent
def summary():
    paths=list((ROOT/'logs'/'epochs').glob('*.csv'))
    assert len(paths)==20
    metrics=pd.concat([pd.read_csv(p) for p in paths])
    best=pd.read_csv(ROOT/'data'/'checkpoints.csv')
    fig,axs=plt.subplots(2,2,figsize=(8,5.75),sharex=True,sharey='col')
    fig.subplots_adjust(left=.102,right=.982,top=.835,bottom=.195,hspace=.35,wspace=.22)
    plt.rcParams.update({'pdf.fonttype':42})
    fig.text(.041,.961,'Supplementary Figure S1',fontsize=10,color='#30516B',fontweight='bold',ha='left')
    fig.text(.041,.91,'Training and validation across ten initialisations',fontsize=16,fontweight='bold',color='#1B2738')
    for r,(arch,name,color) in enumerate([('shallow','Two layers','#996024'),('deep','Four layers','#12547E')]):
        for c,(metric,title) in enumerate([('training_BCE','Training loss'),('validation_mAP','Validation mAP')]):
            ax=axs[r,c]
            d=metrics.query('encoder == @arch').pivot(index='epoch',columns='seed',values=metric)
            assert d.shape==(40,10)
            ax.set_axisbelow(True)
            ax.grid(True,axis='y',color='#d9e1e6',lw=.65)
            ax.spines[['top','right']].set_visible(False)
            ax.spines[['left','bottom']].set_color('#8498A3')
            ax.tick_params(length=3,labelsize=8,colors='#394C58')
            ax.set_xlim(.3,40.8)
            ax.set_xticks([1,10,20,30,40])
            ax.set_ylim((0,.71) if c==0 else (.25,.75))
            ax.set_yticks([0,.2,.4,.6] if c==0 else [.3,.4,.5,.6,.7])
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            if r:ax.set_xlabel('Epoch',fontsize=9)
            ax.set_title('('+chr(97+2*r+c)+')  '+name+'  ·  '+title,fontsize=10,pad=7,loc='left',color='#193447',weight='bold')
            ax.fill_between(d.index,d.quantile(.25,axis=1),d.quantile(.75,axis=1),color=color,alpha=.18,lw=0)
            ax.plot(d.index,d.values,color=color,alpha=.27,lw=.65)
            ax.plot(d.index,d.median(axis=1),color=color,lw=1.75)
            if c==1:
                x=best[best.architecture==arch]
                ax.scatter(x.best_epoch,x.best_validation_mAP,facecolor='white',edgecolor='#121D2A',zorder=6,s=16,linewidth=.8)
    fig.legend(handles=[Line2D([],[],color='#93A3AB',lw=.8,label='Individual seed'),Line2D([],[],color='#24485B',lw=1.9,label='Median'),Patch(facecolor='#C4D6DF',label='Middle 50%'),Line2D([],[],marker='o',ms=4,markeredgewidth=.8,markeredgecolor='#121D2A',markerfacecolor='white',ls='',label='Selected checkpoint')],loc='lower center',ncol=4,bbox_to_anchor=(.5,.055),frameon=False,fontsize=8.8)
    fig.text(.04,.041,'Loss is mean minibatch binary cross-entropy. Validation mAP uses the temporary two-target head on 384 phantoms.',fontsize=8.7,color='#203345')
    fig.text(.04,.015,'Circles mark the first maximum for each seed. Final test scores use refitted classifiers and are excluded from these curves.',fontsize=8.7,color='#203345')
    for ext in ['png','pdf']:
        fig.savefig(ROOT/'figs'/('Figure_S1_training.'+ext),dpi=300,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
if __name__=='__main__':summary()
