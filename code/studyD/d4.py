from common import *
from sklearn.linear_model import LogisticRegression,RidgeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import KFold
MODELS={'Logistic regression':lambda k,s:LogisticRegression(C=1/k,max_iter=3000),'Linear SVM':lambda k,s:SVC(kernel='linear',C=1/k),'Ridge':lambda k,s:RidgeClassifier(alpha=k),
 'Random forest':lambda k,s:RandomForestClassifier(500,random_state=s,n_jobs=1),'Neural network':lambda k,s:MLPClassifier((32,),alpha=1,max_iter=300,random_state=s)}
def score(m,Q):return m.predict_proba(Q)[:,1] if hasattr(m,'predict_proba') and not isinstance(m,(SVC,LogisticRegression)) else m.decision_function(Q)
def cv(getF,y,folds,seed):
    """getF(tr) returns features for this fold; scores for each model and mode"""
    R={(k,l):np.zeros(len(y)) for k in MODELS for l in('leaky','correct')}
    for f in np.unique(folds):
        tr=folds!=f;X=getF(tr)
        for l in('leaky','correct'):
            s=pick(X,y) if l=='leaky' else pick(X[tr],y[tr])
            if s.sum()==0:continue
            Q=X[:,s];Q=(Q-Q[tr].mean(0))/(Q[tr].std(0)+1e-9);k=Q.shape[1]
            for nm,g in MODELS.items():R[nm,l][~tr]=score(g(k,seed).fit(Q[tr],y[tr]),Q[~tr])
    return R
def kf(n,r):
    f=np.zeros(n,int)
    for k,(_,te) in enumerate(KFold(10,shuffle=True,random_state=r).split(np.zeros(n))):f[te]=k
    return f
def boot(S,fn,strata,B=2000):
    rng=np.random.default_rng(5);g=[np.where(strata==u)[0] for u in np.unique(strata)];I=[np.concatenate([rng.choice(a,len(a)) for a in g]) for _ in range(B)]
    return {k:[fn(v,slice(None)),*np.percentile([fn(v,i) for i in I],[2.5,97.5]).tolist()] for k,v in S.items()}
which=sys.argv[1];out={}
if which in('rand_yale','rand_abide'):
    X=np.load(H+('yale/yale_fc.npz' if 'yale' in which else 'abide/fc.npz'))['upper'].astype('f4');rng=np.random.default_rng(900+len(which));y=np.r_[np.ones(100),np.zeros(100)]
    for r in range(20):
        A=X[rng.choice(len(X),200,replace=False)];t=time.time();S=cv(lambda tr:A,y,kf(200,r),r)
        for k,v in S.items():out.setdefault(' | '.join(k),[]).append(auc(v,y))
        if r==0:print(round(time.time()-t),{k:round(v[0],2) for k,v in out.items()},flush=True)
elif which=='real_yale':
    d=np.load(H+'yale/dx_meta.npz');y=d['y'];X=np.load(H+'yale/yale_fc.npz')['upper'].astype('f4')[d['ix']];C=d['cov'].astype(float);T={}
    for r in range(10):
        f=kf(len(y),1000+r);S=cv(lambda tr:X,y,f,r);c=np.zeros(len(y))
        for k in range(10):tr=f!=k;q=(C-C[tr].mean(0))/C[tr].std(0);c[~tr]=LogisticRegression().fit(q[tr],y[tr]).decision_function(q[~tr])
        S['Age, sex and motion only','correct']=c
        for k,v in S.items():T.setdefault(' | '.join(k),[]).append(v)
        print(r,flush=True)
    per={k:[auc(a,y) for a in v] for k,v in T.items()};M={k:np.mean([rankdata(a) for a in v],0) for k,v in T.items()}
    out=boot(M,lambda s,i:auc(s[i],y[i]),y);out={k:dict(auc_averaged_scores=v[0],lo=v[1],hi=v[2],mean_auc_over_repeats=float(np.mean(per[k])),sd_repeats=float(np.std(per[k]))) for k,v in out.items()}
else:
    Z,site,y,age,fd=cohorts();T={};ns=np.array([y[site==k].sum()*(1-y[site==k]).sum() for k in range(3)])
    def wa(s,i):a,b,c=s[i],y[i],site[i];return float(np.dot([auc(a[c==k],b[c==k]) for k in range(3)],ns)/ns.sum())
    for r in range(10):
        S=cv(lambda tr:foldwise(Z,site,tr,age),y,site,r)
        for k,v in S.items():T.setdefault(' | '.join(k),[]).append(v)
    B=np.c_[np.where(np.isnan(age),np.nanmean(age),age),fd];c=np.zeros(len(y))
    for k in range(3):tr=site!=k;q=(B-B[tr].mean(0))/B[tr].std(0);c[~tr]=LogisticRegression().fit(q[tr],y[tr]).decision_function(q[~tr])
    T['Age and motion only | correct']=[c];per={k:[wa(a,slice(None)) for a in v] for k,v in T.items()};M={k:np.mean([rankdata(a) for a in v],0) for k,v in T.items()}
    out=boot(M,wa,site*2+y);out={k:dict(auc_averaged_scores=v[0],lo=v[1],hi=v[2],mean_auc_over_repeats=float(np.mean(per[k])),sd_repeats=float(np.std(per[k]))) for k,v in out.items()}
json.dump(out,open(f'd4_{which}.json','w'),indent=1);print('done',which)
