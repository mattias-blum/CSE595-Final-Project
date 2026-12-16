"""Reproduce the report's charts from the final results archive."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
p=argparse.ArgumentParser(); p.add_argument('--results',required=True); p.add_argument('--out',default='figures'); a=p.parse_args()
r=Path(a.results); out=Path(a.out); out.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.size':9, 'axes.spines.top':False, 'axes.spines.right':False,'axes.labelsize':10,'legend.fontsize':8,'pdf.fonttype':42,'figure.dpi':160})
navy='#00274C'; maize='#C18A00'; teal='#087A80'; purple='#74529D'; gray='#687580'
m=pd.read_csv(r/'tokens.csv',keep_default_na=False); m=m[m.split=='test'].reset_index(drop=True); y=m.label.to_numpy()
fig,ax=plt.subplots(figsize=(3.35,2.60))
for tag,name,c,ls in [('intermediate_mlp_42','Intermediate MLP',navy,'-'),('hidden_mlp_42','Hidden MLP',teal,'--'),('final_mlp_42','Final MLP',purple,'-.'),('observable_all_mlp_42','Observable all MLP',maize,'-'),('uncertainty_mlp_42','Uncertainty MLP',gray,':')]:
 with np.load(r/'predictions'/f'{tag}.npz') as d: pr,re,_=precision_recall_curve(y,d['score'])
 ax.plot(re,pr,label=name,c=c,ls=ls,lw=1.5)
ax.axhline(y.mean(),c='black',lw=0.8,ls=':',label='Prevalence (0.029)'); ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall',ylabel='Precision'); ax.grid(alpha=.15); ax.legend(loc='upper right',frameon=False); fig.tight_layout(pad=.5); fig.savefig(out/'pr.pdf'); plt.close(fig)
c=pd.read_csv(r/'categories.csv'); o=pd.read_csv(r/'onsets.csv')
cats=['object','attribute','relationship','scene']; tags=['observable_all_mlp_42','hidden_mlp_42','intermediate_mlp_42']
names=['Observable all MLP','Hidden MLP','Intermediate MLP']; colors=[maize,teal,navy]
fig,ax=plt.subplots(figsize=(6.8,2.55)); xs=np.arange(5); w=.23
for i,(tag,name,col) in enumerate(zip(tags,names,colors)):
 vals=[c.loc[(c.tag==tag)&(c.category==category),'recall'].item() for category in cats]+[o.loc[o.tag==tag,'recall'].item()]
 bars=ax.bar(xs+(i-1)*w,vals,width=w,label=name,color=col)
 for b,v in zip(bars,vals): ax.annotate(f'{v*100:.0f}',(b.get_x()+b.get_width()/2,v),xytext=(0,2),textcoords='offset points',ha='center',fontsize=8)
ax.set_xticks(xs,['Object\n(n=758)','Attribute\n(n=950)','Relationship\n(n=1,137)','Scene\n(n=74)','Onset\n(n=1,971)']); ax.set(ylim=(0,.85),ylabel='Recall'); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.axvline(3.5,c='#AAAAAA',ls='--',lw=.8); ax.legend(loc='upper center',ncol=3,frameon=False); ax.grid(axis='y',alpha=.16); fig.tight_layout(pad=.7); fig.savefig(out/'category.pdf'); plt.close(fig)
l=pd.read_csv(r/'learning.csv')
fig,ax=plt.subplots(figsize=(3.35,2.55))
for key,name,col,ls,mk in [('hidden','Hidden',teal,'-','o'),('combined_pre','Combined pre',navy,'--','s'),('uncertainty','Uncertainty',maize,'-','^')]:
 d=l[l.features==key].sort_values('train_images'); ax.plot(d.train_images,d.validation_ap,label=name,c=col,ls=ls,marker=mk,ms=4,lw=1.4)
ax.axhline(.0312986,c='black',ls=':',lw=.8,label='Val. prevalence'); ax.set(xlabel='Training images',ylabel='Validation AP',ylim=(0,.62),xlim=(0,1650)); ax.set_xticks([0,400,800,1200,1582]); ax.grid(alpha=.15); ax.legend(loc='center right',frameon=False); fig.tight_layout(pad=.5); fig.savefig(out/'learning.pdf'); plt.close(fig)
