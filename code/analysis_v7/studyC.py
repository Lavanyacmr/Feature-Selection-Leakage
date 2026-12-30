import numpy as np,pandas as pd,json,ctypes,sys
from sklearn.covariance import ledoit_wolf
from scipy.stats import rankdata,t as Tt
L=ctypes.CDLL('scripts/klr2.so');p_=lambda a:a.ctypes.data_as(ctypes.c_void_p);Cs=np.logspace(-4,2,7)
def fit(K,fold,Y):
    out=np.zeros(Y.shape);ch=np.zeros((len(Y),3),'i4');L.run(p_(K),K.shape[1],p_(fold),3,p_(Y),len(Y),p_(Cs),7,ctypes.c_ulonglong(1),p_(out),p_(ch),1);return out,ch
def auc(s,y):
    r=rankdata(s);a=y.sum();return (r[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a))
q=pd.read_csv('c3/qc.csv');P=pd.read_csv('x_on/ds002748/participants.tsv',sep='\t').set_index('participant_id');coh=['ds002748','ds005917','ds006731']
m=(q.cohort=='ds002748')&(q.group=='depr');q.loc[m,'dx']=[1 if str(P['ICD-10'][s]).startswith('F32') else -1 for s in q['sub'][m]]
q=q[(q.dx>=0)&~(q.excl_fd|q.excl_fd05|q.excl_roi)].reset_index(drop=True)
N=160;iu=np.triu_indices(N,1);Z=np.stack([np.load(f'c3/{c}/{s}/{s}_FCz_dosenbach160.npy')[iu] for c,s in zip(q.cohort,q['sub'])])
fo0=np.array([coh.index(c) for c in q.cohort]);R=Z-np.array([Z[fo0==k].mean(0) for k in range(3)])[fo0];R-=R.mean(1,keepdims=True);R/=np.linalg.norm(R,axis=1,keepdims=True);S=np.triu(R@R.T,1);o=np.argsort(S.ravel())[::-1][:5];n=len(q)
print('top similarities',[(q['sub'][a//n],q['sub'][a%n],round(float(S.ravel()[a]),2)) for a in o])
def LW(maxs=None):
    C=[]
    for c,s,tr in zip(q.cohort,q['sub'],q.tr):
        x=np.loadtxt(f'c3/{c}/{s}/{s}_ROISignals_dosenbach160.csv',delimiter=',');x=x[:int(round(maxs/tr))] if maxs else x;x=(x-x.mean(0))/x.std(0);v,_=ledoit_wolf(x);d=np.sqrt(np.diag(v));C.append(v/np.outer(d,d))
    return np.array(C)
def logm(C):w,V=np.linalg.eigh(C);return (V*np.log(np.clip(w,1e-12,None))[:,None,:])@V.transpose(0,2,1)
def tang(C,tr,Lg):
    s,Q=np.linalg.eigh(Lg[tr].mean(0));W=(Q*np.exp(-s/2))@Q.T;T=logm(W@C@W);d=np.arange(N);return np.c_[T[:,d,d],np.sqrt(2)*T[:,iu[0],iu[1]]]
def eb1(z):
    n=len(z);g=z.mean(0);d=z.var(0,ddof=1);gb,t2,m,v=g.mean(),g.var(ddof=1),d.mean(),d.var(ddof=1);lam=(m*m+2*v)/v;th=(m**3+m*v)/v;gs,ds=g.copy(),d.copy();ss=((z-g)**2).sum(0)
    for _ in range(50):gs=(n*t2*g+ds*gb)/(n*t2+ds);ds=(th+.5*(ss+n*(g-gs)**2))/(n/2+lam-1)
    return gs,ds
def foldwise(X,site,age,tr):
    ag=np.where(np.isnan(age),np.nanmean(age[tr]),age);ag=ag-ag[tr].mean();ids=np.unique(site[tr]);A=np.c_[(site[tr][:,None]==ids).astype(float),ag[tr]];B=np.linalg.lstsq(A,X[tr],rcond=None)[0]
    w=np.array([(site[tr]==i).mean() for i in ids]);al=w@B[:-1];sd=np.sqrt(((X[tr]-A@B)**2).mean(0));sd[sd==0]=1;Zs=(X-al-np.outer(ag,B[-1]))/sd;out=np.empty_like(X)
    for s in range(3):
        g,d=eb1(Zs[site==s]);out[site==s]=(Zs[site==s]-g)/np.sqrt(d)*sd+al+np.outer(ag[site==s],B[-1])
    return out
def leaky(X,site,age,y):
    ag=np.where(np.isnan(age),np.nanmean(age),age);ag=ag-ag.mean();A=np.c_[(site[:,None]==np.arange(3)).astype(float),ag,y];B=np.linalg.lstsq(A,X,rcond=None)[0];al=np.bincount(site)/len(site)@B[:3];sd=np.sqrt(((X-A@B)**2).mean(0));cv=A[:,3:]@B[3:];Zs=(X-al-cv)/sd;out=np.empty_like(X)
    for s in range(3):g,d=eb1(Zs[site==s]);out[site==s]=(Zs[site==s]-g)/np.sqrt(d)*sd
    return out+al+cv
def kern(f):
    K=np.zeros((3,n,n),'f4')
    for k in range(3):
        tr=fo!=k;X=f(tr);X=(X-X[tr].mean(0))/(X[tr].std(0,ddof=1)+1e-12);K[k]=X@X.T
    return K
drop=[q['sub'][a%n] for a in o if S.ravel()[a]>.6];print('removed as duplicates',drop)
keep=~q['sub'].isin(drop).values;q=q[keep].reset_index(drop=True);Z=Z[keep];n=len(q);fo=np.array([coh.index(c) for c in q.cohort],'i4');y=q.dx.values.astype(float);age=q.age.values.astype(float)
w=np.array([y[fo==k].sum()*(1-y[fo==k]).sum() for k in range(3)])
by=lambda s,y:np.array([auc(s[fo==k],y[fo==k]) for k in range(3)]);wa=lambda s,y:float(by(s,y)@w/w.sum())
C=LW();Lg=logm(C);K=kern(lambda tr:foldwise(tang(C,tr,Lg),fo,age,tr));s,ch=fit(K,fo,y[None].copy());s=s[0]
rng=np.random.default_rng(2026);Pm=np.tile(y,(1000,1))
for i in range(1000):
    for k in range(3):j=np.where(fo==k)[0];Pm[i,j]=rng.permutation(y[j])
sp,_=fit(K,fo,Pm);null=np.array([wa(a,b) for a,b in zip(sp,Pm)]);bs=[]
for _ in range(2000):
    v=[]
    for k in range(3):
        a=np.where((fo==k)&(y==1))[0];b=np.where((fo==k)&(y==0))[0];i=np.r_[rng.choice(a,len(a)),rng.choice(b,len(b))];v.append(auc(s[i],y[i]))
    bs.append(np.array(v)@w/w.sum())
r=dict(n=n,patients=int(y.sum()),controls=int(n-y.sum()),by_cohort_n={c:[int(y[fo==k].sum()),int((1-y[fo==k]).sum())] for k,c in enumerate(coh)},auc=wa(s,y),ci=np.percentile(bs,[2.5,97.5]).tolist(),p=(1+(null>=wa(s,y)).sum())/1001,null_mean=null.mean(),null95=np.percentile(null,95),by_cohort=dict(zip(coh,by(s,y).round(3).tolist())),chosen_C=Cs[ch[0]].tolist(),accuracy=float(((s>0)==(y==1)).mean()),sens=float((s>0)[y==1].mean()),spec=float((s<=0)[y==0].mean()))
D={};go=lambda name,K:D.__setitem__(name,[round(wa(fit(K,fo,y[None].copy())[0][0],y),3)]+by(fit(K,fo,y[None].copy())[0][0],y).round(3).tolist())
go('no harmonisation',kern(lambda tr:tang(C,tr,Lg)));go('leaky ComBat with diagnosis',kern(lambda tr:leaky(tang(C,tr,Lg),fo,age,y)));go('Fisher-z, fold-wise ComBat',kern(lambda tr:foldwise(Z,fo,age,tr)))
def pick(A,y):m=len(y);z=(A-A.mean(0))/A.std(0);r=((y-y.mean())/y.std())@z/m;t=Tt.ppf(.995,m-2);return np.abs(r)>t/np.sqrt(m-2+t*t)
def sel(tr,lk):
    X=foldwise(Z,fo,age,tr);u=np.ones(n,bool) if lk else tr;return X[:,pick(X[u],y[u])]
go('Fisher-z, selection on everyone (leaky)',kern(lambda tr:sel(tr,True)));go('Fisher-z, selection on training cohorts',kern(lambda tr:sel(tr,False)))
C2=LW(225);L2=logm(C2);go('first 225 s',kern(lambda tr:foldwise(tang(C2,tr,L2),fo,age,tr)))
B=np.c_[np.where(np.isnan(age),np.nanmean(age),age),q.fd.values];go('age and motion alone',kern(lambda tr:B))
r['descriptive']=D;r=json.loads(json.dumps(r,default=float));json.dump(r,open('c3/studyC_results.json','w'),indent=1);np.savez('c3/studyC_scores.npz',s=s,y=y,fold=fo,null=null);q.to_csv('c3/studyC_sample.csv',index=False);print(json.dumps(r,indent=1))
