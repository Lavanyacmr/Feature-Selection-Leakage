# OLD FORMULA 2: this file uses an earlier version of the harmonisation formula. The current version is in code/revision/ (see README.md).
import json,numpy as np
from scipy.stats import norm
exec(open('/path/to/project/scripts/audit.py').read().split("L=lambda")[0].split("def th")[0])
def th(ns,pi,pe,c,om,cov=True,var=True):
    ns=np.array(ns,float);pi=np.array(pi);Ds=ns*pi*(1-pi);D=Ds.sum();ce=c+np.mean(om/ns*(1-Ds/D)) if var else 0;o=[]
    for t in range(len(ns)):
        m=np.arange(len(ns))!=t;n,q=ns[m],pi[m];pb=(n*q).sum()/n.sum();S=(n*(q-pb)*q).sum();Dt=Ds[m].sum();A=S+2*ce*Dt;V=A*A/D+(2*A*Dt/D if cov else 0)+Dt;o.append(norm.cdf(A*np.sqrt(pe)/(D*np.sqrt(V))/2**.5))
    return float(np.mean(o))
s=open('/path/to/project/scripts/audit.py').read();ns0={};exec(s[s.index('B={'):s.index('L=lambda')],ns0);R=json.load(open('/path/to/project/yale/harm_audit.json'))
cfg={'sim':(ns0['B'],[40]*8,4170.6,4106.9,4000),'abide':(ns0['B'],[40]*8,49.3,1043.3,12880),'five':(ns0['F'],[120,70,55,50,40],49.3,1054.3,12880),'twelve':(ns0['T'],[24]*12,57.6,1059.1,12880)};out=[]
for r in R:
    D,ns,pm,pr,p=cfg[r['data']];n=np.array(ns);pi=np.round(n*np.array(D[r['design']]))/n
    for clf,pe,ob in(('mean-difference',pm,r['ob_full']),('ridge',pr,r['ob_ridge'])):
        f=lambda pe,**k:th(ns,pi,pe,r['c'],r['omega'],**k);out.append(dict(data=r['data'],design=r['design'],clf=clf,observed=ob,full=f(pe),no_cov=f(pe,cov=False),no_var=f(pe,var=False),independent=f(p)))
    assert abs(out[-2]['full']-r['new_full'])<1e-9 and abs(out[-1]['full']-r['new_ridge'])<1e-9
json.dump(out,open('d3.json','w'),indent=1)
for clf in('mean-difference','ridge'):
    for g,nm in((lambda r:r['data']=='sim','sim'),(lambda r:r['data']!='sim','abide')):
        for k in('full','no_cov','no_var','independent'):
            e=np.array([r[k]-r['observed'] for r in out if r['clf']==clf and g(r)]);print(clf,nm,k,len(e),'MAE %.3f bias %+.3f max %.3f'%(abs(e).mean(),e.mean(),abs(e).max()))
