import sys;sys.path.insert(0,'/path/to/project/d4')
from common import *
which=sys.argv[1];X0=np.load(H+('yale/yale_fc.npz' if which=='yale' else 'abide/fc.npz'))['upper'].astype('f4');rng=np.random.default_rng(1100+len(which));p=X0.shape[1]
std=lambda A:(A-A.mean(0))/(A.std(0)+1e-9)
def dist(lam,n1,n0,a,seed,draws=4000):   # formula 1 for each random vector u
    n=n1+n0;z=norm.ppf(1-a/2);m=2*norm.pdf(z)/a;mu2=(1+2*z*norm.pdf(z)/a)/n;l=np.sort(np.clip(lam,0,None))[::-1][:n-1];u=np.random.default_rng(seed).standard_normal((draws,len(l)))**2;u/=u.sum(1,keepdims=True)
    inv=(u@l**2)/(u@l)**2+n*(1-mu2)/(a*p*m*m)-n*(1-mu2)/p;return norm.cdf(np.sqrt(1/np.maximum(inv-1,1e-9))*n/np.sqrt(2*n1*n0))
out=dict(E1=[],E3=[]);S=[(n//2,n//2,None) for n in((100,200,400) if which=='yale' else (100,200,400,800))]
if which=='yale':S.append((67,147,np.load(H+'yale/dx_meta.npz')['ix']))
for n1,n0,ix in S:
    n=n1+n0;o=[];f=[];t=Tt.ppf(.995,n-2);c=t/np.sqrt(n-2+t*t)
    for i in range(200):
        A=std(X0[rng.choice(len(X0),n,replace=False) if ix is None else ix]);y=rng.permutation(np.r_[np.ones(n1),np.zeros(n0)]).astype('f4');r=((y-y.mean())/y.std())@A/n;w=np.sign(r)*(np.abs(r)>c);o.append(auc(A@w,y) if w.any() else np.nan)
        if i<(5 if ix is None else 1):f.append(dist(np.linalg.eigvalsh((A@A.T).astype('f8')),n1,n0,.01,i))
    f=np.concatenate(f);o=np.array(o);o=o[~np.isnan(o)];lo,hi=np.percentile(f,[2.5,97.5]);d=dict(data=which,n1=n1,n0=n0,pred=float(f.mean()),lo=float(lo),hi=float(hi),obs=float(o.mean()),olo=float(np.percentile(o,2.5)),ohi=float(np.percentile(o,97.5)),inside=float(((o>=lo)&(o<=hi)).mean()),above=float((o>hi).mean()),used=len(o));out['E1'].append(d);print({k:round(v,3) if isinstance(v,float) else v for k,v in d.items()},flush=True)
json.dump(out,open(f'e_{which}.json','w'),indent=1)
def rid(P,y,Q):
    k=P.shape[1];m,s=P.mean(0),P.std(0)+1e-9;P=(P-m)/s;Q=(Q-m)/s;return Q@(P.T@np.linalg.solve((P@P.T).astype('f8')+k*np.eye(len(P)),y-y.mean()))
for d in(0,.2,.4,.6):
    R=[]
    for i in range(40):
        pm=rng.permutation(len(X0));y=np.zeros(len(X0));y[pm[:100]]=1;rest=pm[200:];y[rng.permutation(rest)[:len(rest)//2]]=1
        j=rng.choice(p,200,replace=False);X=X0.copy();X[:,j]+=np.outer(y,d*X0[:,j].std(0)*rng.choice([-1,1],200)).astype('f4')
        a=pm[:200];A=X[a];b=y[a];f=rng.permutation(np.arange(200)%10);sL=np.zeros(200);sC=np.zeros(200);al=pick(A,b)
        for k in range(10):
            tr=f!=k
            for v,s in((sL,al),(sC,pick(A[tr],b[tr]))):
                if s.any():v[~tr]=rid(A[tr][:,s],b[tr],A[~tr][:,s])
        R.append((auc(sL,b),auc(sC,b),auc(rid(A[:,al],b,X[rest][:,al]),y[rest]) if al.any() else .5))
    R=np.array(R);e=dict(data=which,d=d,leaky=R[:,0].mean(),correct=R[:,1].mean(),truth=R[:,2].mean(),se=(R.std(0)/40**.5).tolist());e={k:float(v) if isinstance(v,np.floating) else v for k,v in e.items()};out['E3'].append(e);print(e,flush=True);json.dump(out,open(f'e_{which}.json','w'),indent=1)
