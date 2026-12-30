import numpy as np
from scipy.stats import norm,rankdata
import os
R=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))+'/'   # project folder
src=open(R+'simulations/harmonisation_leakage_sim.py').read().split('if __name__')[0];exec(src)
h=open(R+'code/analysis_v7/harm.py').read();exec(h[h.index('def meandiff'):h.index('def rho2')])
g_=open(R+'code/analysis_v7/harm2.py').read();exec(g_[g_.index('def fitc'):g_.index('def go(')])
def cohorts():
    d=np.load(R+'results/studyC/three_cohorts_fisherz.npz');return d['Z'].astype('f8'),d['site'],d['y'].astype(float),d['age'],d['fd']
def parts(ns,pi,t):
    ns=np.array(ns,float);pi=np.array(pi);Ds=ns*pi*(1-pi);D=Ds.sum();m=np.arange(len(ns))!=t;n,q=ns[m],pi[m];pb=(n*q).sum()/n.sum();return (n*(q-pb)*q).sum(),Ds[m].sum(),D
def ce(ns,pi,c,om):
    ns=np.array(ns,float);pi=np.array(pi);Ds=ns*pi*(1-pi);return c+np.mean(om/ns*(1-Ds/Ds.sum()))
def arg(kind,S,T,D,p,c):
    if kind=='pub':A=S+2*c*T;return A*np.sqrt(p)/(D*np.sqrt(2*(A*A/D+2*A*T/D+T)))
    k=1-c;B=S+c*T;return (B+c*k*T)*np.sqrt(p)/(D*k*np.sqrt(2*(B*B/D+2*B*k*T/D+k*k*T)))
def pred(kind,ns,pi,pe,cc):
    pe=np.broadcast_to(pe,len(ns));return np.array([norm.cdf(arg(kind,*parts(ns,pi,t),pe[t],cc)) for t in range(len(ns))])
def het(ns,pi,pe,k,dl):
    ns=np.array(ns,float);pi=np.array(pi);k=np.array(k);dl=np.array(dl);c=1-k;Ds=ns*pi*(1-pi);D=Ds.sum();vb=(dl*Ds).sum()/D**2;o=[];pe=np.broadcast_to(pe,len(ns))
    for t in range(len(ns)):
        m=np.arange(len(ns))!=t;pb=(ns[m]*pi[m]).sum()/ns[m].sum();G=(k[m]*ns[m]*(pi[m]-pb)*pi[m]+c[m]*ns[m]*pi[m]*(1-pb)).sum();Kc=(k[m]*dl[m]*Ds[m]).sum()/D;H=(k[m]**2*dl[m]*Ds[m]).sum()
        E=G*(k[t]*dl[t]/D+c[t]*vb)+c[t]*Kc;V=G*G*vb+2*G*Kc+H;o.append(norm.cdf(E*np.sqrt(pe[t])/(k[t]*np.sqrt(dl[t])*np.sqrt(2*V))))
    return np.array(o)
def pes_site(X,site,S,lam=1.):
    E=X-np.array([X[site==s].mean(0) for s in range(S)])[site];r1=[];r2=[]
    for s in range(S):
        tr=site!=s;sd=E[tr].std(0)+1e-9;Z=E[tr]/sd;Q=E[~tr]/sd;n=len(Q);off=~np.eye(n,dtype=bool);G=Q@Q.T;r1.append((np.diag(G).mean()-G[off].mean())**2/G[off].var())
        k=Q@Z.T;H=G-k@np.linalg.solve(Z@Z.T+lam*X.shape[1]*np.eye(tr.sum()),k.T);r2.append((np.diag(H).mean()-H[off].mean())**2/H[off].var())
    return np.array(r1),np.array(r2)
def by(X,y,site,S,f):return np.array([auc(f(X,y,site==s),y[site==s]) for s in range(S)])
def shuffle(y,site,rng):
    b=y.copy()
    for k in np.unique(site):j=np.where(site==k)[0];b[j]=rng.permutation(y[j])
    return b
