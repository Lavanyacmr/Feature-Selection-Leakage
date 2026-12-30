"""Harmonisation leakage under the null: ComBat fitted on all participants with diagnosis kept, versus fold-wise ComBat.
Labels carry no feature information. Only the patient ratio per site changes between designs.
Run: python harmonisation_leakage_sim.py"""
import json
# ComBat leakage under the null: labels carry no feature information beyond site prevalence
import numpy as np
from scipy.stats import rankdata
def auc(s,y):
    r=rankdata(s); n1=y.sum(); n0=len(y)-n1
    return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def eb(Z,site,S):
    g=np.zeros((S,Z.shape[1]));d=np.ones((S,Z.shape[1]))
    for s in np.unique(site):
        z=Z[site==s];n=len(z);gh=z.mean(0);dh=z.var(0,ddof=1);gb=gh.mean();t2=gh.var(ddof=1);m=dh.mean();v=dh.var(ddof=1)
        lam=(m*m+2*v)/v;th=(m**3+m*v)/v;gs,ds=gh.copy(),dh.copy()
        ss=((z-gh)**2).sum(0)
        for _ in range(30):
            gs=(n*t2*gh+ds*gb)/(n*t2+ds); ds=(th+.5*(ss+n*(gh-gs)**2))/(n/2+lam-1)
        g[s],d[s]=gs,ds
    return g,d
def design(site,S,y=None):
    B=np.eye(S)[site]; return B if y is None else np.c_[B,y]
def combat(X,site,S,y=None,only_mean=False):
    A=design(site,S,y); B=np.linalg.lstsq(A,X,rcond=None)[0]
    w=np.bincount(site,minlength=S)/len(site); al=w@B[:S]; sd=np.sqrt(((X-A@B)**2).mean(0))
    cov=0 if y is None else np.outer(y,B[S]); Z=(X-al-cov)/sd
    g,d=eb(Z,site,S)
    if only_mean: d[:]=1
    return (Z-g[site])/np.sqrt(d[site])*sd+al+cov
def foldwise(X,site,S,te):
    tr=~te;ids=np.unique(site[tr]);m=np.searchsorted(ids,site[tr]);k=len(ids)
    A=np.eye(k)[m];B=np.linalg.lstsq(A,X[tr],rcond=None)[0];al=(np.bincount(m)/len(m))@B;sd=np.sqrt(((X[tr]-A@B)**2).mean(0))
    Z=(X-al)/sd;g,d=eb(Z,site,S);return (Z-g[site])/np.sqrt(d[site])
def ridge(X,y,te,lam=1.):
    tr=~te;mu=X[tr].mean(0);sd=X[tr].std(0);A=(X[tr]-mu)/sd;K=A@A.T;yy=y[tr]-y[tr].mean()
    al=np.linalg.solve(K+lam*X.shape[1]*np.eye(tr.sum()),yy);return ((X[te]-mu)/sd)@(A.T@al)
def ev(Xf,y,site,S):
    P=np.empty(len(y))
    for s in range(S):
        te=site==s;P[te]=ridge(Xf(te),y,te)
    return auc(P,y),np.mean([auc(P[site==s],y[site==s]) for s in range(S)])

if __name__ == "__main__":
    rng=np.random.default_rng(2026);p=9730;S=6;n=60;site=np.repeat(np.arange(S),n);REP=40;out=[]
    # algebra check: least-squares site + diagnosis model, mean correction only
    y=np.concatenate([rng.permutation((np.arange(n)<round(n*q)).astype(int)) for q in [.1,.2,.4,.5,.6,.8]])
    X=rng.standard_normal((S*n,50));B=np.linalg.lstsq(design(site,S,y),X,rcond=None)[0];Xc=X-B[:S][site]
    dbar=np.array([y[site==s].mean() for s in range(S)]);m=np.array([Xc[site==s].mean(0) for s in range(S)])
    print("site means after leaky mean-only harmonisation equal (patient ratio x estimated diagnosis effect):",np.allclose(m,np.outer(dbar,B[S])))
    for name,prev in [("equal, 1/2 patients at every site",[.5]*6),("equal, 1/3 patients at every site",[1/3]*6),("mild imbalance",[.25,.30,.35,.40,.45,.30]),
                      ("moderate imbalance",[.20,.30,.40,.50,.60,.30]),("strong imbalance",[.15,.25,.40,.60,.75,.85])]:
        L=[];F=[]
        for _ in range(REP):
            y=np.concatenate([rng.permutation((np.arange(n)<round(n*q)).astype(int)) for q in prev])
            X=rng.standard_normal((S*n,p))+(rng.standard_normal((S,p))*.4)[site]
            c=combat(X,site,S,y);L.append(ev(lambda t:c,y,site,S));F.append(ev(lambda t:foldwise(X,site,S,t),y,site,S))
        L=np.array(L);F=np.array(F);se=lambda v:v.std(ddof=1)/np.sqrt(REP)
        r=dict(design=name,patient_ratio=[round(q,3) for q in prev],sd_ratio=round(float(np.std(prev)),3),leaky_pooled=round(L[:,0].mean(),3),leaky_pooled_se=round(se(L[:,0]),3),leaky_within=round(L[:,1].mean(),3),leaky_within_se=round(se(L[:,1]),3),
               foldwise_pooled=round(F[:,0].mean(),3),foldwise_pooled_se=round(se(F[:,0]),3),foldwise_within=round(F[:,1].mean(),3),foldwise_within_se=round(se(F[:,1]),3));out.append(r);print(r,flush=True)
    json.dump(dict(n_sites=S,n_per_site=n,p=p,replicates=REP,results=out),open("harmonisation_leakage_results.json","w"),indent=1,default=float)
