# Check of formula 2 algebra: toy Gaussian simulation with a CONSTANT scale shift k=1-c, and derivative of the published vs exact-in-c expression at c=0
import numpy as np
from scipy.stats import norm,rankdata
def parts(ns,pi,t):
    ns=np.array(ns,float);pi=np.array(pi);Ds=ns*pi*(1-pi);D=Ds.sum();m=np.arange(len(ns))!=t;n,q=ns[m],pi[m];pb=(n*q).sum()/n.sum();return (n*(q-pb)*q).sum(),Ds[m].sum(),D
def pub(S,T,D,p,c):A=S+2*c*T;return A*np.sqrt(p)/(D*np.sqrt(2*(A*A/D+2*A*T/D+T)))
def exact(S,T,D,p,c):k=1-c;B=S+c*T;return (B+c*k*T)*np.sqrt(p)/(D*k*np.sqrt(2*(B*B/D+2*B*k*T/D+k*k*T)))
B={'equal':[.5]*8,'moderate':[.2,.3,.4,.5,.6,.3,.4,.5],'strong':[.15,.25,.35,.45,.55,.65,.75,.85]};h=1e-6
for nm,ns,pi,p in[(k,[40]*8,v,1040) for k,v in B.items()]+[('three cohorts',[66,43,23],[46/66,25/43,12/23],60)]:
    x=[parts(ns,pi,t) for t in range(len(ns))]
    print(nm,'d(arg)/dc at 0: published %.3f exact %.3f'%tuple(np.mean([(f(*q,p,h)-f(*q,p,-h))/(2*h) for q in x]) for f in(pub,exact)),'| AUC at c=-.13: %.3f / %.3f; c=.03: %.3f / %.3f'%tuple(np.mean([norm.cdf(f(*q,p,c)) for q in x]) for c in(-.13,.03) for f in(pub,exact)))
rng=np.random.default_rng(1)
def auc(s,y):r=rankdata(s);a=y.sum();return (r[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a))
def sim(ns,pi,p,c,R):
    site=np.repeat(np.arange(len(ns)),ns);y=np.concatenate([np.r_[np.ones(round(n*q)),np.zeros(n-round(n*q))] for n,q in zip(ns,pi)]);pis=np.array([y[site==s].mean() for s in range(len(ns))]);D=(np.array(ns)*pis*(1-pis)).sum();o=[]
    for _ in range(R):
        e=rng.standard_normal((len(y),p));e-=np.array([e[site==s].mean(0) for s in range(len(ns))])[site];b=(y-pis[site])@e/D
        X=(1-c)*(e+np.outer(pis[site]-y,b))+np.outer(y,b)
        o.append(np.mean([auc(X[site==t]@((y[site!=t]-y[site!=t].mean())@X[site!=t]),y[site==t]) for t in range(len(ns))]))
    return np.mean(o),np.std(o)/R**.5,pis
for nm,ns,pi in(('three cohorts',[66,43,23],[46/66,25/43,12/23]),('strong',[40]*8,B['strong'])):
    for p,c in((60,-.13),(200,-.13),(60,-.05),(60,.1)):
        o,se,ps=sim(ns,pi,p,c,1500 if len(ns)==3 else 400);x=[parts(ns,ps,t) for t in range(len(ns))];print(nm,p,c,'simulated %.3f (%.3f) published %.3f exact %.3f'%(o,se,*[np.mean([norm.cdf(f(*q,p,c)) for q in x]) for f in(pub,exact)]))
