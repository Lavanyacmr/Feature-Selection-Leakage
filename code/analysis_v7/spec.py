"""Spectral version of the leaky-AUC formula. Uses only the eigenvalues lam of the kernel XX' (no labels).
1/r^2 = sum(lam^2 u^2)/(sum(lam u^2))^2 + n(1-mu2)[1/(alpha p m^2) - 1/p],  u = random unit vector (stands for unknown labels)
AUC = E_u Phi( sqrt(r^2/(1-r^2)) * n/sqrt(2 n1 n0) )"""
import numpy as np,json
from scipy.stats import norm
def spectral(lam,n1,n0,a,p,rng,B=4000):
    n=n1+n0;z=norm.ppf(1-a/2);m=2*norm.pdf(z)/a;mu2=(1+2*z*norm.pdf(z)/a)/n;lam=np.sort(lam)[::-1][:n-1]
    u=rng.standard_normal((B,len(lam)))**2;u/=u.sum(1,keepdims=True)
    inv=(u@lam**2)/(u@lam)**2+n*(1-mu2)*(1/(a*p*m*m)-1/p);q=1/np.maximum(inv-1,1e-9);return norm.cdf(np.sqrt(q)*n/np.sqrt(2*n1*n0)).mean()
if __name__=='__main__':
    rng=np.random.default_rng(9)
    for tag,f,g in(('yale','yale/yale_fc.npz','yale/studyA_yale.json'),('abide','abide/fc.npz','yale/studyA_abide.json')):
        X=np.load(f)['upper'].astype('f4');R=json.load(open(g))
        for r in R:
            n=r['n1']+r['n0'];v=[]
            for _ in range(4):
                A=X[rng.choice(len(X),n,replace=False)];A=(A-A.mean(0))/A.std(0);lam=np.clip(np.linalg.eigvalsh((A@A.T).astype('f8')),0,None);v.append(spectral(lam,r['n1'],r['n0'],r['alpha'],X.shape[1],rng))
            r['formula_spectral']=round(float(np.mean(v)),3);print(tag,r['n1'],r['n0'],r['alpha'],'independent',r['formula_independent'],'average',r['formula_corrected'],'spectral',r['formula_spectral'],'observed',r['observed'],flush=True)
        json.dump(R,open(g,'w'),indent=1)
    for n1,n0,p in((100,100,12720),(1000,1000,12720)):    # independent features must give the old formula
        n=n1+n0;E=rng.standard_normal((n,p),dtype='f4');E-=E.mean(0);print('independent check',n,round(spectral(np.clip(np.linalg.eigvalsh((E@E.T).astype('f8')),0,None),n1,n0,.01,p,rng,1000),3))
