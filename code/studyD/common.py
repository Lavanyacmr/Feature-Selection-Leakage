import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np,json,sys,time,pandas as pd,warnings
from scipy.stats import norm,rankdata,t as Tt
warnings.filterwarnings('ignore');H='/path/to/project/'
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../leakage_calculator'))
import leakage_calculator as LC
def auc(s,y):
    r=rankdata(s);a=y.sum();return float((r[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a)))
def pick(A,y,al=.01):
    m=len(y);z=(A-A.mean(0))/(A.std(0)+1e-12);r=((y-y.mean())/y.std()).astype('f4')@z/m;t=Tt.ppf(1-al/2,m-2);return np.abs(r)>t/np.sqrt(m-2+t*t)
def eb1(z):
    n=len(z);g=z.mean(0);d=z.var(0,ddof=1);gb,t2,m,v=g.mean(),g.var(ddof=1),d.mean(),d.var(ddof=1);lam=(m*m+2*v)/v;th=(m**3+m*v)/v;gs,ds=g.copy(),d.copy();ss=((z-g)**2).sum(0)
    for _ in range(30):gs=(n*t2*g+ds*gb)/(n*t2+ds);ds=(th+.5*(ss+n*(g-gs)**2))/(n/2+lam-1)
    return gs,ds
def foldwise(X,site,tr,age=None):
    ids=np.unique(site[tr]);A=(site[tr][:,None]==ids).astype('f4');w=A.mean(0)
    if age is not None:ag=np.where(np.isnan(age),np.nanmean(age[tr]),age);ag=(ag-ag[tr].mean()).astype('f4');A=np.c_[A,ag[tr]]
    B=np.linalg.lstsq(A,X[tr],rcond=None)[0];al=w@B[:len(ids)];sd=np.sqrt(((X[tr]-A@B)**2).mean(0));sd[sd==0]=1
    c=np.outer(ag,B[-1]) if age is not None else 0;Zs=(X-al-c)/sd;out=np.empty_like(X)
    for s in np.unique(site):g,d=eb1(Zs[site==s]);out[site==s]=(Zs[site==s]-g)/np.sqrt(d)*sd+al
    return out+c
def leakycombat(X,site,y,age=None):
    S=site.max()+1;A=np.c_[(site[:,None]==np.arange(S)).astype('f4'),y]
    if age is not None:ag=np.where(np.isnan(age),np.nanmean(age),age);A=np.c_[A,ag-ag.mean()]
    A=A.astype('f4');B=np.linalg.lstsq(A,X,rcond=None)[0];al=np.bincount(site)/len(site)@B[:S];sd=np.sqrt(((X-A@B)**2).mean(0));sd[sd==0]=1;cv=A[:,S:]@B[S:];Zs=(X-al-cv)/sd;out=np.empty_like(X)
    for s in range(S):g,d=eb1(Zs[site==s]);out[site==s]=(Zs[site==s]-g)/np.sqrt(d)*sd
    return (out+al+cv).astype('f4')
def cohorts():   # packaged version: uses the file in results/studyC
    d=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../results/studyC/three_cohorts_fisherz.npz'));return d['Z'],d['site'],d['y'],d['age'],d['fd']
