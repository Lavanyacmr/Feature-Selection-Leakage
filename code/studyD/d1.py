from common import *
M=np.logspace(-3,3,7);NAMES=['correct','a scaling','b tuning','c harmonisation','d selection','e harmonisation + selection','f all four']
def run(X,site,y,age=None,w=None):
    S=site.max()+1;res={k:np.zeros((S,7)) for k in NAMES};L=leakycombat(X,site,y,age);allL=pick(L,y)
    for t in range(S):
        tr=site!=t;F=foldwise(X,site,tr,age)
        # for selection on everyone the features are the same fold-wise harmonised ones, as in Study C
        for D,ls,nm in((F,False,'correct'),(F,True,'d selection'),(L,False,'c harmonisation'),(L,True,'e harmonisation + selection')):
            s=(allL if D is L else pick(F,y)) if ls else pick(D[tr],y[tr])
            for sc in((False,True) if nm in('correct','e harmonisation + selection') else (False,)):
                u=slice(None) if sc else tr;Q=D[:,s];Q=(Q-Q[u].mean(0))/(Q[u].std(0)+1e-9);P=Q[tr];k=P.shape[1]
                if k==0:v=[.5]*7
                else:
                    e,U=np.linalg.eigh((P@P.T).astype('f8'));b=U.T@(y[tr]-y[tr].mean());K=(Q[~tr]@P.T)@U
                    v=[auc(K@(b/(e+m*k)),y[~tr]) for m in M]
                res[{('correct',True):'a scaling',('e harmonisation + selection',True):'f all four'}.get((nm,sc),nm)][t]=v
    w=np.ones(S)/S if w is None else w/w.sum();o={k:float(w@v[:,3]) for k,v in res.items()}
    o['b tuning']=float((w@res['correct']).max());o['f all four']=float((w@res['f all four']).max());return o
if __name__=='__main__':
    which=sys.argv[1]
    if which=='real':
        Z,site,y,age,_=cohorts();w=np.array([y[site==k].sum()*(1-y[site==k]).sum() for k in range(3)]);r=run(Z,site,y,age,w);print(r)
    else:
        B={"equal":[.5]*8,"moderate":[.20,.30,.40,.50,.60,.30,.40,.50],"strong":[.15,.25,.35,.45,.55,.65,.75,.85]}
        X=np.load(H+'abide/fc.npz')['upper'].astype('f4');info=pd.read_csv(H+'abide/info.csv');pools=[np.where(info.SITE_ID==s)[0] for s in['NYU','UM_1','USM','UCLA_1','PITT','MAX_MUN','TRINITY','YALE']]
        seed=int(sys.argv[2]);rng=np.random.default_rng(500+seed);site=np.repeat(np.arange(8),40);r={k:[] for k in B}
        for i in range(15):
            for k,pr in B.items():
                y=np.concatenate([rng.permutation(np.r_[np.ones(round(40*q)),np.zeros(40-round(40*q))]) for q in pr])
                t0=time.time();r[k].append(run(X[np.concatenate([rng.choice(p,40,replace=False) for p in pools])],site,y))
                if i==0:print(k,round(time.time()-t0,1),r[k][-1],flush=True)
        which+=str(seed)
    json.dump(r,open(f'd1_{which}.json','w'),indent=1)
