# OLD FORMULA 2: this file uses an earlier version of the harmonisation formula. The current version is in code/revision/ (see README.md).
"""Closed-form within-site AUC produced by ComBat fitted on everyone with diagnosis kept (no real signal), and its test.
d' = A*sqrt(pe) / ( D*sqrt(A^2/D + T) ),  AUC = Phi(d'/sqrt2)
 D = sum n_s pi_s(1-pi_s) over all sites; over TRAINING sites: S = sum n_s (pi_s-pibar)pi_s, T = S + sum n_s pi_s(1-pi_s); A = S + c*T
 c = mean over features of 1-1/sqrt(delta*), the class shift left by the variance-scaling step (0 for mean-only correction)
 pe = 1/mean squared feature correlation (incl. the diagonal 1/p): label-free"""
import numpy as np,json,sys
from scipy.stats import norm
exec(open('handover/Project_handover_v6/simulations/harmonisation_leakage_sim.py').read().split('if __name__')[0])
def theory(ns,pi,pe,c):
    ns=np.array(ns,float);pi=np.array(pi);D=(ns*pi*(1-pi)).sum();out=[]
    for t in range(len(ns)):
        m=np.arange(len(ns))!=t;n,q=ns[m],pi[m];pb=(n*q).sum()/n.sum();S=(n*(q-pb)*q).sum();T=S+(n*q*(1-q)).sum();A=S+c*T
        out.append(norm.cdf(A*np.sqrt(pe)/(D*np.sqrt(A*A/D+T))/2**.5))
    return float(np.mean(out))
def combat2(X,site,S,y,mean_only=False):
    A=design(site,S,y);B=np.linalg.lstsq(A,X,rcond=None)[0];w=np.bincount(site,minlength=S)/len(site);al=w@B[:S];sd=np.sqrt(((X-A@B)**2).mean(0))+1e-9
    cov=np.outer(y,B[S]);Z=(X-al-cov)/sd;g,d=eb(Z,site,S)
    if mean_only:d[:]=1
    c=float((1-1/np.sqrt(d)).mean());return (Z-g[site])/np.sqrt(d[site])*sd+al+cov,c
def meandiff(X,y,te):
    tr=~te;mu=X[tr].mean(0);sd=X[tr].std(0)+1e-9;w=((X[tr]-mu)/sd).T@(y[tr]-y[tr].mean());return ((X[te]-mu)/sd)@w
def within(Xh,y,site,S,f):return np.mean([auc(f(Xh,y,site==s),y[site==s]) for s in range(S)])
def rho2(X,site):    # after removing site means
    E=X-np.array([X[site==s].mean(0) for s in np.unique(site)])[site];E/=E.std(0)+1e-9;K=E@E.T;return (K.astype('f8')**2).sum()/(len(X)*X.shape[1])**2-1/(len(X)-len(np.unique(site)))
def labels(rng,ns,prev):return np.concatenate([rng.permutation((np.arange(n)<round(n*q)).astype(int)) for n,q in zip(ns,prev)])
DES=[("equal 1/2",[.5]*8),("equal 1/3",[1/3]*8),("mild",[.25,.30,.35,.40,.45,.30,.35,.40]),("moderate",[.20,.30,.40,.50,.60,.30,.40,.50]),("strong",[.15,.25,.35,.45,.55,.65,.75,.85])]
def experiment(getX,ns,pe,rng,R,tag):
    S=len(ns);site=np.repeat(np.arange(S),ns);res=[]
    for name,prev in DES:
        o={k:[] for k in('mean_only','full','full_ridge','foldwise')};cs=[];pis=None
        for _ in range(R):
            y=labels(rng,ns,prev);X=getX();a,_=combat2(X,site,S,y,True);b,c=combat2(X,site,S,y);cs.append(c);pis=[y[site==s].mean() for s in range(S)]
            o['mean_only'].append(within(a,y,site,S,meandiff));o['full'].append(within(b,y,site,S,meandiff));o['full_ridge'].append(within(b,y,site,S,ridge))
            o['foldwise'].append(np.mean([auc(ridge(foldwise(X,site,S,site==s),y,site==s),y[site==s]) for s in range(S)]))
        c=np.mean(cs);d=dict(data=tag,design=name,pe=round(pe),c=round(c,4),theory_mean_only=round(theory(ns,pis,pe,0),3),obs_mean_only=round(np.mean(o['mean_only']),3),theory_full=round(theory(ns,pis,pe,c),3),
            obs_full=round(np.mean(o['full']),3),se=round(np.std(o['full'])/np.sqrt(R),3),obs_full_ridge=round(np.mean(o['full_ridge']),3),obs_foldwise=round(np.mean(o['foldwise']),3),foldwise_se=round(np.std(o['foldwise'])/np.sqrt(R),3));res.append(d);print(d,flush=True)
    return res
if __name__=='__main__':
    rng=np.random.default_rng(2026);R=int(sys.argv[1]);out=[]
    ns=[40]*8;site=np.repeat(np.arange(8),40);p=5000
    out+=experiment(lambda:rng.standard_normal((320,p),dtype='f4')+(rng.standard_normal((8,p))*.4).astype('f4')[site],ns,p,rng,R,'independent, simulated')
    import pandas as pd
    Xa=np.load('abide/fc.npz')['upper'].astype('f4');info=pd.read_csv('abide/info.csv');sites=['NYU','UM_1','USM','UCLA_1','PITT','MAX_MUN','TRINITY','YALE']
    pools=[np.where(info.SITE_ID==s)[0] for s in sites]
    get=lambda:Xa[np.concatenate([rng.choice(q,40,replace=False) for q in pools])]
    r2=np.mean([rho2(get(),site) for _ in range(5)]);print('ABIDE mean squared feature correlation',r2)
    out+=experiment(get,ns,1/r2,rng,R,'ABIDE, 8 real sites, random labels')
    json.dump(out,open('yale/harm.json','w'),indent=1,default=float)
