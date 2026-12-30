import numpy as np,json
from scipy.stats import rankdata,spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
def auc(s,y):
    r=rankdata(s);a=y.sum();return (r[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a))
R={};g=np.random.default_rng(1)
m=np.load('yale/dx_meta.npz');y=m['y'];o=np.load('yale/dx_obs.npz');S=o['S'];n=len(y);null=np.concatenate([np.load(f'yale/dx_null_{h}.npy') for h in(0,1)])
a=np.array([auc(s,y) for s in S]);bs=[]
for _ in range(2000):
    i=g.integers(0,n,n)
    if 0<y[i].sum()<n: bs.append(np.mean([auc(s[i],y[i]) for s in S]))
p=1/(1+np.exp(-S));pr=p>.5
R['B1']=dict(n=n,patients=int(y.sum()),auc=a.mean(),sd_rep=a.std(),ci=list(np.percentile(bs,[2.5,97.5])),p=(1+(null>=a.mean()).sum())/(len(null)+1),null_mean=null.mean(),null_sd=null.std(),null95=np.percentile(null,95),auc_first5=a[:5].mean(),
  sens=pr[:,y==1].mean(),spec=(~pr)[:,y==0].mean(),brier=((p-y)**2).mean(),brier_base=y.mean()*(1-y.mean()),auc_adjusted_features=np.mean([auc(s,y) for s in o['Sc']]),chosen=np.bincount(o['ch'].ravel(),minlength=7).tolist())
cov=m['cov'];c=[]
for r in range(20):
    s=np.zeros(n)
    for tr,te in KFold(10,shuffle=True,random_state=1000+r).split(cov):
        z=(cov-cov[tr].mean(0))/cov[tr].std(0);s[te]=LogisticRegression(C=1).fit(z[tr],y[tr]).decision_function(z[te])
    c.append(auc(s,y))
R['B1']['auc_age_sex_motion']=np.mean(c)
q=np.load('yale/sev_res.npz');P,O=q['P'],q['O'];r=q['obs'];nu=q['null'];N=P.shape[1];b=[]
for _ in range(2000):
    i=g.integers(0,N,N);b.append(np.mean([np.corrcoef(x[i],z[i])[0,1] for x,z in zip(P,O)]))
R['B2']=dict(n=N,r=r.mean(),sd_rep=r.std(),ci=list(np.percentile(b,[2.5,97.5])),p=(1+(nu>=r.mean()).sum())/(len(nu)+1),null_mean=nu.mean(),null_sd=nu.std(),null95=np.percentile(nu,95),r_first5=r[:5].mean(),spearman=np.mean([spearmanr(x,z)[0] for x,z in zip(P,O)]),r2cv=1-((P-O)**2).sum()/(O**2).sum())
R=json.loads(json.dumps(R,default=float));json.dump(R,open('yale/studyB_results.json','w'),indent=1);print(json.dumps(R,indent=1))
