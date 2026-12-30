# OLD FORMULA 2: this file uses an earlier version of the harmonisation formula. The current version is in code/revision/ (see README.md).
import json,numpy as np
from scipy.stats import norm,rankdata,t as Tt
def th(ns,pi,pe,c,om,new,mo=False):
    ns=np.array(ns,float);pi=np.array(pi);Ds=ns*pi*(1-pi);D=Ds.sum();ce=0 if mo else c+np.mean(om/ns*(1-Ds/D));o=[]
    for t in range(len(ns)):
        m=np.arange(len(ns))!=t;n,q=ns[m],pi[m];pb=(n*q).sum()/n.sum();S=(n*(q-pb)*q).sum();Dt=Ds[m].sum();A=S+2*ce*Dt
        V=A*A/D+2*A*Dt/D+Dt if new else A*A/D+S+Dt
        o.append(norm.cdf(A*np.sqrt(pe)/(D*np.sqrt(V))/2**.5))
    return float(np.mean(o))
B={"equal 1/2":[.5]*8,"equal 1/3":[1/3]*8,"mild":[.25,.30,.35,.40,.45,.30,.35,.40],"moderate":[.20,.30,.40,.50,.60,.30,.40,.50],"strong":[.15,.25,.35,.45,.55,.65,.75,.85]}
F={'five sites, unequal sizes, moderate':[.25,.45,.35,.55,.40],'five sites, unequal sizes, strong':[.20,.75,.35,.60,.85]};T={'twelve small sites, moderate':[.25,.33,.42,.50,.58,.33,.42,.50,.25,.33,.42,.58],'twelve small sites, strong':[.17,.25,.33,.42,.50,.58,.67,.75,.83,.21,.38,.71]}
L=lambda f:json.load(open('yale/'+f));out=[];e={'old':[],'new':[],'oldr':[],'newr':[]}
for tag,R,DS,ns,pp in(('sim',L('harm2_sim.json'),B,[40]*8,(4170.6,4106.9)),('abide',L('harm2_abide0.json')+L('harm2_abide1.json'),B,[40]*8,(49.3,1043.3)),('five',L('harm3_five.json'),F,[120,70,55,50,40],(49.3,1054.3)),('twelve',L('harm3_twelve.json'),T,[24]*12,(57.6,1059.1))):
    for r in R:
        n=np.array(ns);pi=np.round(n*np.array(DS[r['design']]))/n;g=lambda pe,new,mo=False:th(ns,pi,pe,r['c'],r['omega'],new,mo)
        r.update(data=tag,new_mean_only=g(pp[0],1,True),old_full=g(pp[0],0),new_full=g(pp[0],1),old_ridge=g(pp[1],0),new_ridge=g(pp[1],1));out.append(r)
        print(tag,r['design'][:34],'| mean-only new %.3f obs %.3f'%(r['new_mean_only'],r['ob_mean_only']),'| full old %.3f new %.3f obs %.3f'%(r['old_full'],r['new_full'],r['ob_full']),'| ridge old %.3f new %.3f obs %.3f'%(r['old_ridge'],r['new_ridge'],r['ob_ridge']))
for a,b in(('old_full','ob_full'),('new_full','ob_full'),('old_ridge','ob_ridge'),('new_ridge','ob_ridge')):
    d=np.array([abs(r[a]-r[b]) for r in out]);print(a,'mean error %.4f max %.4f'%(d.mean(),d.max()))
json.dump(out,open('yale/harm_audit.json','w'),indent=1,default=float)
# is the A1 value a true limit? independent features, no signal: sign score vs classifier trained in CV after leaky selection
import sys;sys.path.insert(0,'gh/leakage-calculator');import leakage_calculator as C
def auc(s,y):r=rankdata(s);a=y.sum();return (r[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a))
rng=np.random.default_rng(8)
for n,p,al in((600,3000,.01),(1000,5000,.05)):
    a=[];b=[]
    for _ in range(12):
        X=rng.standard_normal((n,p));y=np.r_[np.ones(n//2),np.zeros(n//2)];X=(X-X.mean(0))/X.std(0);r=(2*y-1)@X/n;tc=Tt.ppf(1-al/2,n-2);k=np.abs(r)>tc/np.sqrt(n-2+tc*tc);Q=X[:,k];a.append(auc(Q@np.sign(r[k]),y));f=rng.permutation(n)%10;s=np.zeros(n)
        for h in range(10):
            u=f!=h;Z=Q[u];s[~u]=Q[~u]@np.linalg.solve(Z.T@Z+.1*n*np.eye(Q.shape[1]),Z.T@(2*y[u]-1))
        b.append(auc(s,y))
    print('independent',n,p,al,'formula %.3f sign score %.3f trained ridge %.3f'%(C.leaky_auc(n//2,n//2,al,p),np.mean(a),np.mean(b)))
