# Reviewer check: does letting the scale differ BY COHORT explain the below-chance AUC? Toy data only, then prediction with label-free cohort variances.
import numpy as np
from scipy.stats import norm,rankdata
def auc(s,y):r=rankdata(s);a=y.sum();return (r[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a))
def het(ns,pi,pe,k,dl):
    ns=np.array(ns,float);pi=np.array(pi);k=np.array(k);dl=np.array(dl);c=1-k;Ds=ns*pi*(1-pi);D=Ds.sum();vb=(dl*Ds).sum()/D**2;o=[]
    for t in range(len(ns)):
        m=np.arange(len(ns))!=t;pb=(ns[m]*pi[m]).sum()/ns[m].sum();G=(k[m]*ns[m]*(pi[m]-pb)*pi[m]+c[m]*ns[m]*pi[m]*(1-pb)).sum();Kc=(k[m]*dl[m]*Ds[m]).sum()/D;H=(k[m]**2*dl[m]*Ds[m]).sum()
        E=G*(k[t]*dl[t]/D+c[t]*vb)+c[t]*Kc;V=G*G*vb+2*G*Kc+H;o.append(norm.cdf(E*np.sqrt(pe)/(k[t]*np.sqrt(dl[t])*np.sqrt(2*V))))
    return np.array(o)
ns=[66,43,23];pi=[46/66,25/43,12/23];w=np.array([46*20,25*18,12*11]);rng=np.random.default_rng(3)
site=np.repeat(range(3),ns);y=np.concatenate([np.r_[np.ones(a),np.zeros(b)] for a,b in((46,20),(25,18),(12,11))]);D=sum(n*q*(1-q) for n,q in zip(ns,pi));pis=np.array(pi)[site]
def sim(p,dl,k,R=1500):
    dl=np.array(dl);k=np.array(k);o=[]
    for _ in range(R):
        e=rng.standard_normal((132,p))*np.sqrt(dl)[site][:,None];e-=np.array([e[site==s].mean(0) for s in range(3)])[site];b=(y-pis)@e/D
        X=k[site][:,None]*(e+np.outer(pis-y,b))+np.outer(y,b);o.append([auc(X[site==t]@((y[site!=t]-y[site!=t].mean())@X[site!=t]),y[site==t]) for t in range(3)])
    return np.mean(o,0)
for dl in([1,1,1],[1.38,.72,.54],[1.38,.72,1.38]):
    k=1/np.sqrt(dl);a=sim(60,dl,k);b=het(ns,pi,60,k,dl);print('toy, cohort variances',dl,'simulated',a.round(3),'mean %.3f'%a.mean(),'| site-specific formula',b.round(3),'mean %.3f'%b.mean())
# label-free inputs from the three cohorts
d=np.load(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','..')+'/results/studyC/three_cohorts_fisherz.npz');Z=d['Z'].astype('f8');si=d['site']
E=Z-np.array([Z[si==k].mean(0) for k in range(3)])[si];r1=[];r2=[]
for s in range(3):
    tr=si!=s;sd=E[tr].std(0)+1e-9;P=E[tr]/sd;Q=E[~tr]/sd;n=len(Q);off=~np.eye(n,dtype=bool);G=Q@Q.T;K=Q@P.T;Hh=G-K@np.linalg.solve(P@P.T+P.shape[1]*np.eye(tr.sum()),K.T)
    for M,L in((G,r1),(Hh,r2)):L.append((np.diag(M).mean()-M[off].mean())**2/M[off].var())
print('p_e by held-out cohort: MD',np.round(r1,1),'ridge',np.round(r2,1))
sd2=(E**2).mean(0);dl=np.array([(Z[si==k].var(0,ddof=1)/sd2).mean() for k in range(3)]);k=np.array([(1/np.sqrt(Z[si==j].var(0,ddof=1)/sd2)).mean() for j in range(3)])
for nm,pe in(('mean difference',np.mean(r1)),('ridge',np.mean(r2))):
    b=het(ns,pi,pe,1/np.sqrt(dl),dl);print(nm,'site-specific prediction',b.round(3),'mean %.3f'%b.mean())
