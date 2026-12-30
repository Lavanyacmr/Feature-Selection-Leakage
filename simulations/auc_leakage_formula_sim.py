"""Closed-form AUC produced by whole-sample feature selection, checked by simulation (null and non-null). Run: python auc_leakage_formula_sim.py"""
import numpy as np, json
from scipy.stats import norm, rankdata
def auc(s,y):
    r=rankdata(s); n1=y.sum(); n0=len(y)-n1
    return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def form(n1,n0,groups,a):
    """groups: list of (n_edges, true d). returns leaky AUC, honest (independent-sample) AUC"""
    n=n1+n0; zc=norm.ppf(1-a/2); S=Q=M=T=0
    for p,d in groups:
        th=d*np.sqrt(n1*n0/n)
        up=norm.sf(zc-th); lo=norm.cdf(-zc-th)
        Eup=th*up+norm.pdf(zc-th); Elo=-(th*lo-norm.pdf(-zc-th))
        E2=(1+th**2)*(up+lo)+ (zc+th)*norm.pdf(zc-th)+(zc-th)*norm.pdf(zc+th)
        S+=p*(Eup+Elo); Q+=p*E2; M+=p*(up+lo); T+=p*(up-lo)*d
    k=np.sqrt(n/(n1*n0))              # z -> cohen d
    dl=S*k/np.sqrt(M*1.0)             # leaky separation, within-class unit noise
    # within-class noise is depleted: total SS n -> n - z^2
    dl=dl/np.sqrt(1-(Q/M)/n)
    dh=T/np.sqrt(M)
    return norm.cdf(dl/2**.5),norm.cdf(dh/2**.5),M
def sel(X,y,a,zc):
    n=len(y); yy=(y-y.mean())/y.std(); Xs=(X-X.mean(0))/X.std(0)
    r=yy@Xs/n; t=r*np.sqrt((n-2)/(1-r**2))
    from scipy.stats import t as T
    c=T.ppf(1-a/2,n-2); return (np.sign(r)*(abs(t)>c)),Xs
rng=np.random.default_rng(7); out=[]
p=12720;a=.01
def run(n1,n0,groups,reps):
    n=n1+n0; y=np.r_[np.ones(n1,int),np.zeros(n0,int)]
    d=np.concatenate([np.full(q,dd) for q,dd in groups]); L=[];C=[];H=[]
    for _ in range(reps):
        X=rng.standard_normal((n,p),dtype=np.float32); X+=np.outer(y-.5,d).astype(np.float32)
        w,Xs=sel(X,y,a,None); L.append(auc(Xs@w,y))
        # leak-free 10-fold: select in train, score test
        f=np.empty(n,int); 
        for c in (0,1):
            i=np.where(y==c)[0]; f[i]=rng.permutation(len(i))%10
        s=np.empty(n)
        for k in range(10):
            tr=f!=k; wk,_=sel(X[tr],y[tr],a,None); s[~tr]=(((X[~tr]-X[tr].mean(0))/X[tr].std(0))@wk)/max(1,np.sqrt(abs(wk).sum()))
        C.append(np.mean([auc(s[f==k],y[f==k]) for k in range(10) if 0<y[f==k].sum()<(f==k).sum()]))
    fl,fh,_=form(n1,n0,groups,a)
    r=dict(n1=n1,n0=n0,groups=groups,formula_leaky=round(fl,3),sim_leaky=round(np.mean(L),3),sd=round(np.std(L),3),formula_honest=round(fh,3),sim_leakfree=round(np.mean(C),3)); print(r,flush=True); out.append(r)
print("NULL")
for n1,n0,R in [(20,20,20),(49,20,20),(100,100,20),(250,250,10),(250,750,6),(1000,1000,4)]: run(n1,n0,[(p,0.)],R)
print("WITH TRUE SIGNAL: 2% of edges, d=0.2")
for n1,n0,R in [(50,50,20),(100,100,20),(250,250,10),(1000,1000,4)]: run(n1,n0,[(int(p*.98),0.),(p-int(p*.98),.2)],R)
json.dump(out,open('auc_leakage_results.json','w'),default=float,indent=1)
