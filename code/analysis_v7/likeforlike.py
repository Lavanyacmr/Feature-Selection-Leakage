"""Planned comparison: identical Fisher-z features, p<0.01 edge selection and logistic model; selection on everyone vs inside training folds. 20 repeats."""
import numpy as np,json,sys
sys.path.insert(0,'scripts')
from klrtest import run
from scipy.stats import rankdata,t as T
from sklearn.model_selection import KFold
def auc(s,y):
    r=rankdata(s);a=y.sum();return (r[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a))
d=np.load('yale/dx_meta.npz');y=d['y'];X=np.load('yale/yale_fc.npz')['upper'].astype('f4')[d['ix']];n=len(y);Cs=np.logspace(-4,2,7)
def pick(A,y):
    m=len(y);z=(A-A.mean(0))/A.std(0);r=((y-y.mean())/y.std())@z/m;t=T.ppf(.995,m-2);return np.abs(r)>t/np.sqrt(m-2+t*t)
allsel=pick(X,y);o={'leaky':[],'leakfree':[]}
for r in range(20):
    KL=np.zeros((10,n,n),'f4');KF=KL.copy();fo=np.zeros(n,'i4')
    for f,(tr,te) in enumerate(KFold(10,shuffle=True,random_state=1000+r).split(X)):
        fo[te]=f
        for K,s in((KL,allsel),(KF,pick(X[tr],y[tr]))):
            q=X[:,s];q=(q-q[tr].mean(0))/q[tr].std(0,ddof=1);K[f]=q@q.T
    for k,K in(('leaky',KL),('leakfree',KF)):
        v,_=run(K,fo,y[None].copy(),Cs,7000+r);o[k].append(auc(v[0],y))
R={k:dict(auc=round(float(np.mean(v)),3),sd_over_repeats=round(float(np.std(v)),3)) for k,v in o.items()};R['edges_selected_on_everyone']=int(allsel.sum());print(R);json.dump(R,open('yale/like_for_like.json','w'),indent=1)
