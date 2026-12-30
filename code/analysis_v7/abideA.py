"""Study A on real ABIDE connectivity, 20 sites with RANDOM labels. Diagnosis is never loaded."""
import numpy as np,json
from scipy.stats import norm,rankdata,t as T
X=np.load('/path/to/project/abide/fc.npz')['upper'].astype('f4');N,p=X.shape;rng=np.random.default_rng(2026)
def auc(s,y):
    r=rankdata(s);a=y.sum();b=len(y)-a;return(r[y==1].sum()-a*(a+1)/2)/(a*b)
def std(A): A=A-A.mean(0);return A/np.sqrt((A*A).mean(0))
def rho2(A):          # label-free: mean squared correlation between features, bias corrected
    n=len(A);K=(A@A.T).astype('f8');m=(K*K).sum()/(n*A.shape[1])**2;return max(0,(m-1/(n-1))/(1-1/(n-1))-0)
def pred(n1,n0,a,r2):
    n=n1+n0;z=norm.ppf(1-a/2);mt=2*norm.pdf(z)/a;mu2=(1+2*z*norm.pdf(z)/a)/n
    q=1/(n*(1-mu2)*(1/(a*p*mt**2)+r2));return norm.cdf(np.sqrt(q)*n/np.sqrt(2*n1*n0)),np.sqrt(q/(1+q))
def sel(A,y,a):
    n=len(y);yy=(y-y.mean())/y.std();r=yy@A/n;tc=T.ppf(1-a/2,n-2);c=tc/np.sqrt(n-2+tc**2);return np.sign(r)*(np.abs(r)>c)
def ridgecv(A,y,w,leaky,a,folds):
    s=np.empty(len(y))
    for k in range(10):
        te=folds==k;tr=~te;mu=A[tr].mean(0);sd=A[tr].std(0)+1e-9
        ww=w if leaky else sel((A[tr]-mu)/sd,y[tr],a);j=np.where(ww!=0)[0]
        if len(j)<2: s[te]=0;continue
        P=(A[tr][:,j]-mu[j])/sd[j];Q=(A[te][:,j]-mu[j])/sd[j];K=P@P.T;al=np.linalg.solve(K+len(j)*np.eye(tr.sum()),y[tr]-y[tr].mean());s[te]=Q@(P.T@al)
    return np.mean([auc(s[folds==k],y[folds==k]) for k in range(10)])
out=[]
for n1,n0 in[(50,50),(100,100),(70,130),(200,200),(400,400)]:
  for a in(.05,.01,.001):
    if n1!=100 and a!=.01: continue
    L=[];C=[];F=[];R=[];E=[]
    for rep in range(40):
        ix=rng.choice(N,n1+n0,replace=False);A=std(X[ix]);y=np.r_[np.ones(n1,int),np.zeros(n0,int)];n=n1+n0
        if rep<10:R.append(rho2(A))
        w=sel(A,y,a);
        if not np.any(w): continue
        s=A@w;L.append(auc(s,y));E.append(np.corrcoef(s,y)[0,1])
        if rep<8:
            fo=np.empty(n,int)
            for c in(0,1):
                q=np.where(y==c)[0];fo[q]=rng.permutation(len(q))%10
            C.append(ridgecv(A,y,w,True,a,fo));F.append(ridgecv(A,y,w,False,a,fo))
    r2=np.mean(R);o,_=pred(n1,n0,a,0);q,rq=pred(n1,n0,a,r2)
    d=dict(n1=n1,n0=n0,alpha=a,mean_sq_feature_corr=round(float(r2),5),formula_independent=round(float(o),3),formula_corrected=round(float(q),3),observed=round(float(np.mean(L)),3),sd=round(float(np.std(L)),3),se=round(float(np.std(L)/np.sqrt(len(L))),3),leaky_ridge_cv=round(float(np.mean(C)),3),leakfree_ridge_cv=round(float(np.mean(F)),3),leakfree_se=round(float(np.std(F)/np.sqrt(len(F))),3));out.append(d);print(d,flush=True)
json.dump(out,open('/path/to/project/yale/studyA_abide.json','w'),indent=1)
