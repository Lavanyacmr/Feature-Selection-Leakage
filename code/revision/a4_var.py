# Issue 2: variance ratios, uncertainty, scan length, motion
import sys;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from lib import *
import pandas as pd
Z,site,y,age,fd=cohorts();q=pd.read_csv(R+'results/studyC/studyC_sample.csv');print('order check',(q.fd.values-fd).__abs__().max(),(q.dx.values==y).all())
E=Z-np.array([Z[site==k].mean(0) for k in range(3)])[site]
def ratios(Z,site,y=None):
    v=np.array([Z[site==k].var(0,ddof=1) for k in range(3)]);n=np.bincount(site);pv=sum((n[k]-1)*v[k] for k in range(3))/len(site);return v,pv
v,pv=ratios(Z,site);print('mean of ratios',(v/pv).mean(1).round(3),'median',np.median(v/pv,axis=1).round(3),'ratio of means',(v.mean(1)/pv.mean()).round(3),'mean variance',v.mean(1).round(4))
print('share of connections: ds002748 > ds005917 %.3f; ds005917 > ds006731 %.3f'%((v[0]>v[1]).mean(),(v[1]>v[2]).mean()))
rng=np.random.default_rng(1);B=[]
for _ in range(500):
    i=np.concatenate([rng.choice(np.where(site==k)[0],(site==k).sum()) for k in range(3)]);a,b=ratios(Z[i],site[i]);B.append((a/pv).mean(1))   # duplicates shrink variance by (n-1)/n
print('bootstrap 95%',np.percentile(B,[2.5,97.5],axis=0).round(2).tolist())
for g in(1,0):
    a=np.array([Z[(site==k)&(y==g)].var(0,ddof=1).mean() for k in range(3)]);print('within','patients' if g else 'controls',(a/pv.mean()).round(2),'raw',a.round(4))
dur=q.groupby('cohort').apply(lambda d:(d.vols*d.tr).iloc[0]).values;vol=q.groupby('cohort').vols.first().values;print('duration s',dur,'volumes',vol)
rel=v.mean(1)/v.mean(1)[0];print('variance relative to ds002748',rel.round(3),'1/duration',(dur[0]/dur).round(3),'1/volumes',(vol[0]/vol).round(3))
for bw in(.09,):
    T=2*bw*dur;print('nominal band-limited dof',T.round(1),'expected sampling var 1/(T-3)',(1/(T-3)).round(4),'left over',(v.mean(1)-1/(T-3)).round(4))
print('FD by cohort',[fd[site==k].mean().round(3) for k in range(3)])
E0=E/np.sqrt(pv);iv=(E0**2).mean(1)
for k in range(3):print('cohort',k,'corr(person mean squared deviation, FD) %.2f'%np.corrcoef(iv[site==k],fd[site==k])[0,1],'person range',np.percentile(iv[site==k],[5,50,95]).round(2))
nz=(Z==0).mean(1);print('people with zero connections',[(nz[site==k]>0).sum() for k in range(3)],'max share',nz.max().round(3))
