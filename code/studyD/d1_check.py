# unplanned check: is AUC 0.27 for leaky harmonisation (three cohorts) a property of the method there? Random labels within cohort.
from d1 import *
Z,site,y,age,_=cohorts();w=np.array([y[site==k].sum()*(1-y[site==k]).sum() for k in range(3)]);rng=np.random.default_rng(77);R=[]
for i in range(150):
    b=y.copy()
    for k in range(3):j=np.where(site==k)[0];b[j]=rng.permutation(y[j])
    R.append(run(Z,site,b,age,w))
o={}
for k in NAMES:v=np.array([r[k] for r in R]);o[k]=dict(mean=v.mean(),lo=np.percentile(v,2.5),hi=np.percentile(v,97.5));print(k,{a:round(b,3) for a,b in o[k].items()})
c=np.array([r['c harmonisation'] for r in R]);print('share <= 0.272',(c<=.2717).mean());o['share_c_at_or_below_real']=float((c<=.2717).mean())
# implementation check against the Study C code: leaky ComBat with all features
L=leakycombat(Z,site,y,age)
for s in range(3):
    m=site==s;print('cohort',s,'group difference kept (mean |d| before/after): %.3f %.3f'%(np.abs(Z[m&(y==1)].mean(0)-Z[m&(y==0)].mean(0)).mean(),np.abs(L[m&(y==1)].mean(0)-L[m&(y==0)].mean(0)).mean()))
src=open(H+'scripts/studyC.py').read();i=src.index('def eb1');j=src.index('def kern');g={'np':np};exec(src[i:j],g)
print('max difference from Study C code: leaky %.2e'%np.abs(g['leaky'](Z.astype('f8'),site,age,y)-L).max(),'foldwise %.2e'%max(np.abs(g['foldwise'](Z.astype('f8'),site,age,site!=k)-foldwise(Z,site,site!=k,age)).max() for k in range(3)))
json.dump(o,open('d1_check.json','w'),indent=1,default=float)
