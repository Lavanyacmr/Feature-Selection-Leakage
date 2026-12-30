# Issue 1 + 2: reproduce the stored three-cohort check, then change one thing at a time. Random labels only, no real diagnosis is analysed.
import sys;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from lib import *
import json
Z,site,y,age,fd=cohorts();S=3;ns=np.bincount(site);pi=[y[site==k].mean() for k in range(3)];N=150;out={}
E0=Z-np.array([Z[site==k].mean(0) for k in range(3)])[site];mu=np.array([Z[site==k].mean(0) for k in range(3)])[site];pv=(E0**2).mean(0);vs=np.array([Z[site==k].var(0,ddof=1) for k in range(3)])
print('n',ns,'pi',np.round(pi,3),'zero-variance features',(vs==0).sum(1))
def run(X,fit,seed=78,label=''):
    rng=np.random.default_rng(seed);md=[];ri=[];cs=[];om=[];K=[]
    for i in range(N):
        b=shuffle(y,site,rng);f,c,w,k=fit(X,b);md.append(by(f,b,site,3,meandiff));ri.append(by(f,b,site,3,ridge));cs.append(c);om.append(w);K.append(k)
    md=np.array(md);ri=np.array(ri);c=np.mean(cs);om=np.mean(om,0);K=np.mean(K,0);cc=ce(ns,pi,c,om);p1,p2=pes_site(X,site,3);r=dict(c=c,omega=om.tolist(),c_e=cc,k_by_cohort=K.tolist())
    for nm,o,p in(('md',md,p1),('ridge',ri,p2)):
        r[nm]=dict(obs=o.mean(),se=o.mean(1).std()/N**.5,obs_by=o.mean(0).round(3).tolist(),pe=p.round(0).tolist(),pub=pred('pub',ns,pi,p.mean(),cc).mean(),full=pred('full',ns,pi,p.mean(),cc).mean(),full_by=pred('full',ns,pi,p.mean(),cc).round(3).tolist(),full_pe_by=pred('full',ns,pi,p,cc).mean())
    out[label]=r;print('\n##',label);print(json.dumps(r,default=lambda v:round(float(v),4)));return r
def full(X,b):      # real leaky ComBat, as in the manuscript
    A=design(site,3,b);B=np.linalg.lstsq(A,X,rcond=None)[0];w=np.bincount(site)/len(site);al=w@B[:3];sd=np.sqrt(((X-A@B)**2).mean(0))+1e-9;cov=np.outer(b,B[3]);Q=(X-al-cov)/sd;g,d=eb(Q,site,3);om=[]
    for s in range(3):
        dh=Q[site==s].var(0,ddof=1);m,v=dh.mean(),dh.var(ddof=1);lam=(m*m+2*v)/v;h=(site==s).sum()/2;om.append(h/(h+lam-1))
    return (Q-g[site])/np.sqrt(d[site])*sd+al+cov,float((1-1/np.sqrt(d)).mean()),np.array(om),(1/np.sqrt(d)).mean(1)
def fixedk(kmat):   # same algebra, scale factors fixed beforehand (no dependence on labels)
    def f(X,b):
        A=design(site,3,b);B=np.linalg.lstsq(A,X,rcond=None)[0];cov=np.outer(b,B[3]);e=X-cov-B[:3][site];return kmat[site]*e+cov,float((1-kmat).mean()),np.zeros(3),kmat.mean(1)
    return f
r0=run(Z,full,label='A real data, real ComBat')
rng=np.random.default_rng(5);ds=[]
for i in range(30):
    b=shuffle(y,site,rng);A=design(site,3,b);B=np.linalg.lstsq(A,Z,rcond=None)[0];sd=np.sqrt(((Z-A@B)**2).mean(0));Q=(Z-A@B)/sd;ds.append(eb(Q,site,3)[1])
dstar=np.mean(ds,0);print('delta* by cohort: mean',dstar.mean(1).round(3),'1-1/sqrt',(1-1/np.sqrt(dstar)).mean(1).round(3))
kv=1/np.sqrt(dstar);run(Z,fixedk(kv),label='B scale factors fixed (label dependence removed)')
kc=np.repeat(kv.mean(1)[:,None],Z.shape[1],1);run(Z,fixedk(kc),label='C one scale per cohort (feature differences removed)')
Eq=E0/np.sqrt(vs)[site]*np.sqrt(pv);Zeq=mu+Eq
cbar=r0['c_e'];run(Zeq,fixedk(np.full((3,Z.shape[1]),1-cbar)),label='D equal variances, one common scale = the assumptions of the full formula')
run(Zeq,full,label='E equal variances, real ComBat (intervention: variances equalised)')
rt=np.array([1.38,.72,.54]);run(mu+Eq*np.sqrt(rt)[site][:,None],full,label='F variances equalised, then cohort ratios 1.38/0.72/0.54 put back')
run(mu+Eq*np.sqrt(np.array([1.38,.72,1.38]))[site][:,None],full,label='G as F, but third cohort given high variance')
# analytic site-specific versions
p1,p2=pes_site(Z,site,3);dl=(vs/pv).mean(1)
for nm,p in(('md',p1),('ridge',p2)):
    print('site-specific formula',nm,'k=1/sqrt(delta):',het(ns,pi,p.mean(),1/np.sqrt(dl),dl).round(3),het(ns,pi,p.mean(),1/np.sqrt(dl),dl).mean().round(3),'| k from ComBat (shrunken):',het(ns,pi,p.mean(),kv.mean(1),dl).round(3),het(ns,pi,p.mean(),kv.mean(1),dl).mean().round(3),'| and p_e by cohort:',het(ns,pi,p,kv.mean(1),dl).round(3),het(ns,pi,p,kv.mean(1),dl).mean().round(3))
json.dump(out,open('three.json','w'),indent=1,default=float)
