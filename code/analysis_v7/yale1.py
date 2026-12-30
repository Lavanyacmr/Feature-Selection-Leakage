import numpy as np,pandas as pd,json
from scipy.stats import norm,rankdata,t as T
f=np.load('yale/yale_fc.npz');X=f['upper'].astype('f4');ids=[str(i) for i in f['ids']]
rd=lambda n:pd.read_csv(f'yale/ph/{n}.tsv',sep='\t').set_index('participant_id').reindex(ids)
i=pd.read_csv('yale/ph/yale_info.csv',index_col=0).reindex(ids);D=rd('diagnosis_binary_table');G=rd('demographics');M=rd('mini');B=rd('bsi')
D=D.apply(pd.to_numeric,errors='coerce');print('dx missing',D.isna().any(axis=1).sum(),D.sum().astype(int).to_dict())
age=pd.to_numeric(G.age_at_test,errors='coerce');print('age missing',age.isna().sum(),'sex',G.Sex.value_counts(dropna=False).to_dict(),'under 18',(age<18).sum(),'BSI dep missing',pd.to_numeric(B.bsi_dep_raw,errors='coerce').isna().sum())
psy=[c for c in D if c.startswith('psychotic')][0]
pat=(D.MDE==1)&(D.bipolar!=1)&(D[psy]!=1);con=(D.fillna(9)==0).all(axis=1)
ok=(i.fd_mean<=.2)&age.notna()&G.Sex.notna()&(i.flat_nodes<=10)
cur=pd.to_numeric(M.mde_current,errors='coerce')==1
for n,m in(('all',pd.Series(True,ids)),('after exclusions',ok)):
    print(n,'patients',(pat&m).sum(),'controls',(con&m).sum(),'| current episode',(pat&cur&m).sum())
for n,g in(('patients',pat),('controls',con)):
    m=g&ok;print(n,'FD excluded %d of %d (%.0f%%)'%((g&(i.fd_mean>.2)).sum(),g.sum(),100*(g&(i.fd_mean>.2)).sum()/g.sum()),'age %.1f (%.1f)'%(age[m].mean(),age[m].std()),'female %.0f%%'%(100*G.Sex[m].astype(str).str.upper().str.startswith('F').mean()),'FD %.3f'%i.fd_mean[m].mean(),'scanner',i.scanner[m].value_counts().to_dict())
Z=X-X.mean(0);Z-=Z.mean(1,keepdims=True);Z/=np.linalg.norm(Z,axis=1,keepdims=True);S=np.triu(Z@Z.T,1);k=np.argsort(S.ravel())[::-1][:4];print('most similar pairs',[(ids[a//410],ids[a%410],round(float(S.ravel()[a]),2)) for a in k])
