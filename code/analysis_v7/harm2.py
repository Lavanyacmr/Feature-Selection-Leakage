# OLD FORMULA 2: this file uses an earlier version of the harmonisation formula. The current version is in code/revision/ (see README.md).
"""Harmonisation leakage, version 2: closed form with the variance-scaling part and ridge. See derivation notes in A2_notes.md
A = S + 2*ce*Dtr ; ce = c + mean_s[ omega_s/n_s*(1-D_s/D) ]  (0 for mean-only)
AUC = Phi( A*sqrt(pe)/(D*sqrt(A^2/D+T))/sqrt2 ), pe = (mean e_i'M e_i)^2 / mean (e_i'M e_j)^2, M = I (mean-difference) or the ridge matrix"""
import numpy as np,json,sys
sys.argv=[sys.argv[0]]+sys.argv[1:]
src=open('scripts/harm.py').read().split("if __name__=='__main__'")[0];exec(src)
def theory2(ns,pi,pe,c,om,mean_only=False):
    ns=np.array(ns,float);pi=np.array(pi);Ds=ns*pi*(1-pi);D=Ds.sum();ce=0 if mean_only else c+np.mean(om/ns*(1-Ds/D));out=[]
    for t in range(len(ns)):
        m=np.arange(len(ns))!=t;n,q=ns[m],pi[m];pb=(n*q).sum()/n.sum();S=(n*(q-pb)*q).sum();T=S+Ds[m].sum();A=S+2*ce*Ds[m].sum()
        out.append(norm.cdf(A*np.sqrt(pe)/(D*np.sqrt(A*A/D+T))/2**.5))
    return float(np.mean(out))
def fitc(X,site,S,y):
    A=design(site,S,y);B=np.linalg.lstsq(A,X,rcond=None)[0];w=np.bincount(site,minlength=S)/len(site);al=w@B[:S];sd=np.sqrt(((X-A@B)**2).mean(0))+1e-9
    cov=np.outer(y,B[S]);Z=(X-al-cov)/sd;g,d=eb(Z,site,S);om=[]
    for s in range(S):
        dh=Z[site==s].var(0,ddof=1);m,v=dh.mean(),dh.var(ddof=1);lam=(m*m+2*v)/v;h=(site==s).sum()/2;om.append(h/(h+lam-1))
    full=(Z-g[site])/np.sqrt(d[site])*sd+al+cov;mo=(Z-g[site])*sd+al+cov
    return full,mo,float((1-1/np.sqrt(d)).mean()),np.array(om)
def pes(X,site,S,lam=1.):       # label-free
    E=X-np.array([X[site==s].mean(0) for s in range(S)])[site];r1=[];r2=[]
    for s in range(S):
        tr=site!=s;sd=E[tr].std(0)+1e-9;Z=E[tr]/sd;Q=E[~tr]/sd;n=len(Q);off=~np.eye(n,dtype=bool);cor=n/(n-1)
        G=Q@Q.T;r1.append((np.diag(G).mean()-G[off].mean())**2/G[off].var())
        k=Q@Z.T;H=G-k@np.linalg.solve(Z@Z.T+lam*X.shape[1]*np.eye(tr.sum()),k.T);r2.append((np.diag(H).mean()-H[off].mean())**2/H[off].var())
    return np.mean(r1),np.mean(r2)
def go(getX,ns,rng,R,tag):
    S=len(ns);site=np.repeat(np.arange(S),ns);res=[];pp=np.mean([pes(getX(),site,S) for _ in range(4)],0);print(tag,'pe',pp.round(1),flush=True)
    for name,prev in DES:
        o={k:[] for k in('mo','fu','fr')};cs=[];oms=[]
        for _ in range(R):
            y=labels(rng,ns,prev);X=getX();f,m,c,om=fitc(X,site,S,y);cs.append(c);oms.append(om)
            for k,X_,fn in(('mo',m,meandiff),('fu',f,meandiff),('fr',f,ridge)):o[k].append(within(X_,y,site,S,fn))
        pi=[y[site==s].mean() for s in range(S)];c=np.mean(cs);om=np.mean(oms,0);se=lambda v:np.std(v)/np.sqrt(R)
        d=dict(data=tag,design=name,runs=R,c=c,omega=om.mean(),th_mean_only=theory2(ns,pi,pp[0],0,om,True),ob_mean_only=np.mean(o['mo']),th_full=theory2(ns,pi,pp[0],c,om),ob_full=np.mean(o['fu']),th_ridge=theory2(ns,pi,pp[1],c,om),ob_ridge=np.mean(o['fr']),se=se(o['fu']))
        d={k:(round(float(v),4) if isinstance(v,(float,np.floating)) else v) for k,v in d.items()};res.append(d);print(' '.join(f'{k}={v}' for k,v in d.items() if k!='data'),flush=True)
    return res
if __name__=='__main__':
    which,R=sys.argv[1],int(sys.argv[2])
    if len(sys.argv)>3: DES=DES[int(sys.argv[3])::2];ns=[40]*8;site=np.repeat(np.arange(8),40)
    if which=='sim':
        rng=np.random.default_rng(31);p=4000;r=go(lambda:rng.standard_normal((320,p),dtype='f4')+(rng.standard_normal((8,p))*.4).astype('f4')[site],ns,rng,R,'independent')
    else:
        import pandas as pd
        rng=np.random.default_rng(32);Xa=np.load('abide/fc.npz')['upper'].astype('f4');info=pd.read_csv('abide/info.csv');pools=[np.where(info.SITE_ID==s)[0] for s in['NYU','UM_1','USM','UCLA_1','PITT','MAX_MUN','TRINITY','YALE']]
        r=go(lambda:Xa[np.concatenate([rng.choice(q,40,replace=False) for q in pools])],ns,rng,R,'ABIDE')
    json.dump(r,open(f'yale/harm2_{which}{sys.argv[3] if len(sys.argv)>3 else ""}.json','w'),indent=1)
