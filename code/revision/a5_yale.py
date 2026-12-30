# Issue 4 + 5: Yale stored scores
import sys;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from lib import *
import json
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
B=R+'results/studyB_yale/';o=np.load(B+'dx_obs.npz');m=np.load(B+'dx_meta.npz');S,Sc,ch=o['S'],o['Sc'],o['ch'];y=m['y'];n=len(y);F=[]
for r in range(20):
    f=np.zeros(n,int)
    for k,(_,te) in enumerate(KFold(10,shuffle=True,random_state=1000+r).split(np.zeros(n))):f[te]=k
    F.append(f)
def wf(s,y,f,weighted=True):
    a=[];w=[]
    for k in range(10):
        j=f==k;p=y[j].sum();q=j.sum()-p
        if p and q:a.append(auc(s[j],y[j]));w.append(p*q if weighted else 1)
    return np.average(a,weights=w)
def cen(s,f):return s-np.array([s[f==k].mean() for k in range(10)])[f]
P=np.array([auc(s,y) for s in S]);W=np.array([wf(s,y,f) for s,f in zip(S,F)]);U=np.array([wf(s,y,f,False) for s,f in zip(S,F)]);C=np.array([auc(cen(s,f),y) for s,f in zip(S,F)])
print('pooled %.3f (sd %.3f, range %.3f-%.3f) | within pair-weighted %.3f (sd %.3f, %.3f-%.3f) | within unweighted %.3f | pooled after centring folds %.3f'%(P.mean(),P.std(),P.min(),P.max(),W.mean(),W.std(),W.min(),W.max(),U.mean(),C.mean()));print('repeats where within > pooled',(W>P).sum())
print('patients per fold min/max',min((y[f==k].sum()) for f in F for k in range(10)),max((y[f==k].sum()) for f in F for k in range(10)))
fm=np.array([[s[f==k].mean() for k in range(10)] for s,f in zip(S,F)]);tp=np.array([[y[f==k].mean() for k in range(10)] for f in F]);trp=np.array([[y[f!=k].mean() for k in range(10)] for f in F]);lo=np.log(trp/(1-trp))
print('corr fold score vs test share: mean %.2f range %.2f %.2f'%(lambda c:(c.mean(),c.min(),c.max()))(np.array([np.corrcoef(a,b)[0,1] for a,b in zip(fm,tp)])),'; fold mean score %.3f vs training log-odds %.3f; corr %.2f slope %.2f'%(fm.mean(),lo.mean(),np.corrcoef(fm.ravel(),lo.ravel())[0,1],np.polyfit(lo.ravel(),fm.ravel(),1)[0]))
print('intercept-only model (training log-odds as score): pooled AUC %.3f'%np.mean([auc(l[f],y) for l,f in zip(lo,F)]))
rng=np.random.default_rng(2);bs=[]
for _ in range(1000):
    i=np.concatenate([rng.choice(np.where(y==g)[0],int((y==g).sum())) for g in(0,1)]);bs.append((np.mean([wf(s[i],y[i],f[i]) for s,f in zip(S,F)])))
print('within-fold bootstrap 95%% %.3f %.3f'%tuple(np.percentile(bs,[2.5,97.5])))
print('scores >0:',(S>0).sum(),'of',S.size,'max %.4f max prob %.3f'%(S.max(),1/(1+np.exp(-S.max()))),'sens',(S>0)[:,y==1].mean(),'spec',(S<=0)[:,y==0].mean(),'penalty choices',np.bincount(ch.ravel(),minlength=7));print('confounds removed: pooled %.3f within %.3f; positive calls %d'%(np.mean([auc(s,y) for s in Sc]),np.mean([wf(s,y,f) for s,f in zip(Sc,F)]),(Sc>0).sum()))
nu=np.concatenate([np.load(B+f'dx_null_{h}.npy') for h in(0,1)]);p=1/(1+np.exp(-S));print('null mean %.3f sd %.3f; p %.4f; two-sided-ish low tail %.3f'%(nu.mean(),nu.std(),(1+(nu>=P.mean()).sum())/1001,(nu<=P.mean()).mean()),'Brier %.4f base %.4f'%(((p-y)**2).mean(),y.mean()*(1-y.mean())))
print('threshold at training prevalence: sens %.3f spec %.3f'%(np.mean([(s>l[f])[y==1].mean() for s,l,f in zip(S,lo,F)]),np.mean([(s<=l[f])[y==0].mean() for s,l,f in zip(S,lo,F)])))
# toy null: random features, random labels, same n and class counts, strong L2 penalty
g=np.random.default_rng(7);a=[];b=[];c=[]
for i in range(150):
    X=g.standard_normal((n,400));yy=g.permutation(y);s=np.zeros(n);f=np.zeros(n,int)
    for k,(tr,te) in enumerate(KFold(10,shuffle=True,random_state=i).split(X)):f[te]=k;s[te]=LogisticRegression(C=1e-4*36046/400/20,max_iter=500).fit(X[tr],yy[tr]).decision_function(X[te])
    a.append(auc(s,yy));b.append(wf(s,yy,f));c.append(auc(cen(s,f),yy))
print('TOY null: pooled %.3f (se %.3f) within %.3f (se %.3f) centred %.3f'%(np.mean(a),np.std(a)/150**.5,np.mean(b),np.std(b)/150**.5,np.mean(c)))
d=np.load(R+'results/studyC/studyC_scores.npz');s,yy,fo=d['s'],d['y'],d['fold'];print('three cohorts: sens %.3f spec %.3f acc %.3f majority %.3f'%((s>0)[yy==1].mean(),(s<=0)[yy==0].mean(),((s>0)==(yy==1)).mean(),yy.mean()),[round(auc(s[fo==k],yy[fo==k]),3) for k in range(3)],'low-tail p',(d['null']<=.4188).mean())
q=np.load(B+'sev_res.npz');print('severity r %.4f first5 %.4f p20 %.4f p5 %.4f'%(q['obs'].mean(),q['obs'][:5].mean(),(1+(q['null']>=q['obs'].mean()).sum())/1001,(1+(q['null']>=q['obs'][:5].mean()).sum())/1001))
