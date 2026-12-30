from common import *
which=sys.argv[1];X0=np.load(H+('yale/yale_fc.npz' if which=='yale' else 'abide/fc.npz'))['upper'].astype('f4');rng=np.random.default_rng(710+len(which));out=[]
def avg(A,n1,n0,al):   # average-correlation version
    n=n1+n0;p=A.shape[1];z=norm.ppf(1-al/2);m=2*norm.pdf(z)/al;mu2=(1+2*z*norm.pdf(z)/al)/n;K=(A@A.T).astype('f8');q=(K*K).sum()/(n*p)**2;r2=max(0,(q-1/(n-1))/(1-1/(n-1)))
    return norm.cdf(np.sqrt(1/(n*(1-mu2)*(1/(al*p*m*m)+r2)))*n/np.sqrt(2*n1*n0))
std=lambda A:(A-A.mean(0))/(A.std(0)+1e-9)
def obs(A,h,rng,als):
    y=rng.permutation(np.r_[np.ones(h),np.zeros(h)]).astype('f4');n=2*h;r=(2*y-1)@A/n;v=[]
    for al in als:
        t=Tt.ppf(1-al/2,n-2);w=np.sign(r)*(np.abs(r)>t/np.sqrt(n-2+t*t));v.append(auc(A@w,y) if w.any() else np.nan)
    return v
ALS=(.05,.01,.001)
for p in(X0.shape[1],2000):
    for n in(60,100,200,400)+((800,) if which=='abide' else ()):
        h=n//2;O=[];F={a:[] for a in ALS};G={a:[] for a in ALS}
        for i in range(60):
            c=rng.choice(X0.shape[1],p,replace=False) if p<X0.shape[1] else slice(None);A=std(X0[rng.choice(len(X0),n,replace=False)][:,c]);O.append(obs(A,h,rng,ALS))
            if i<5:
                lam=np.linalg.eigvalsh((A@A.T).astype('f8'))
                for a in ALS:F[a].append(LC.leaky_auc(h,h,a,p,lam,seed=i));G[a].append(avg(A,h,h,a))
        O=np.array(O)
        for j,a in enumerate(ALS):
            d=dict(data=which,n=n,alpha=a,p=p,observed=float(np.nanmean(O[:,j])),sd=float(np.nanstd(O[:,j])),empty=int(np.isnan(O[:,j]).sum()),full=float(np.mean(F[a])),independent=LC.leaky_auc(h,h,a,p),average=float(np.mean(G[a])));out.append(d);print({k:(round(v,3) if isinstance(v,float) else v) for k,v in d.items()},flush=True)
A=std(X0[rng.choice(len(X0),200,replace=False)]);T={}
t=time.perf_counter();[LC.leaky_auc(100,100,.01,A.shape[1]) for _ in range(100)];T['independent formula']=(time.perf_counter()-t)/100
t=time.perf_counter();[LC.leaky_auc(100,100,.01,A.shape[1],np.linalg.eigvalsh((A@A.T).astype('f8'))) for _ in range(5)];T['full formula']=(time.perf_counter()-t)/5
t=time.perf_counter();[obs(A,100,rng,(.01,)) for _ in range(100)];T['100 simulated label draws']=time.perf_counter()-t
print(T);json.dump(dict(rows=out,time=T),open(f'd2_{which}.json','w'),indent=1)
