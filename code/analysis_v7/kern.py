import numpy as np,pandas as pd,sys,time
from sklearn.model_selection import KFold
name,rep0,rep1=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
f=np.load('yale/yale_shrunkcorr.npz');ids=[str(i) for i in f['ids']];U=f['upper'].astype('f8')
rd=lambda n:pd.read_csv(f'yale/ph/{n}.tsv',sep='\t').set_index('participant_id').reindex(ids).apply(pd.to_numeric,errors='coerce')
i=pd.read_csv('yale/ph/yale_info.csv',index_col=0).reindex(ids);D=rd('diagnosis_binary_table');B=rd('bsi');G=pd.read_csv('yale/ph/demographics.tsv',sep='\t').set_index('participant_id').reindex(ids)
psy=[c for c in D if c.startswith('psychotic')][0]
ok=(i.fd_mean<=.2).values&(i.flat_nodes<=10).values&(np.array(ids)!='sub-pa3016')
pat=((D.MDE==1)&(D.bipolar!=1)&(D[psy]!=1)).values;con=(D==0).all(axis=1).values
keep=ok&(pat|con) if name=='dx' else ok&B.bsi_dep_raw.notna().values
ix=np.where(keep)[0];n=len(ix);N=268;iu=np.triu_indices(N,1)
cov=np.c_[pd.to_numeric(G.age_at_test).values,(G.Sex.astype(str).str.upper().str[0]=='F').astype(float).values,i.fd_mean.values][ix]
y=pat[ix].astype(float) if name=='dx' else B.bsi_dep_raw.values[ix]
if rep0==0: np.savez(f'yale/{name}_meta.npz',ix=ix,y=y,cov=cov,ids=np.array(ids)[ix]);print(name,n,'patients' if name=='dx' else '',int(y.sum()) if name=='dx' else '',flush=True)
C=np.zeros((n,N,N));C[:,iu[0],iu[1]]=U[ix];C+=C.transpose(0,2,1);C[:,range(N),range(N)]=1
w,V=np.linalg.eigh(C);assert w.min()>0
L=(V*np.log(w)[:,None,:])@V.transpose(0,2,1)
d=np.arange(N)
t0=time.time()
for r in range(rep0,rep1):
    K=np.zeros((10,n,n),'f4');fold=np.empty(n,int);Kc=np.zeros_like(K)
    for k,(tr,te) in enumerate(KFold(10,shuffle=True,random_state=1000+r).split(ix)):
        fold[te]=k;s,Q=np.linalg.eigh(L[tr].mean(0));W=(Q*np.exp(-s/2))@Q.T
        a,b=np.linalg.eigh(W@C@W);T=(b*np.log(np.clip(a,1e-12,None))[:,None,:])@b.transpose(0,2,1)
        F=np.c_[T[:,d,d],np.sqrt(2)*T[:,iu[0],iu[1]]].astype('f4')
        mu=F[tr].mean(0);sd=F[tr].std(0,ddof=1);sd[sd==0]=1;Z=(F-mu)/sd;K[k]=Z@Z.T
        if name=='dx':          # features with age, sex, FD removed (training coefficients)
            A=np.c_[np.ones(n),cov];bb=np.linalg.lstsq(A[tr],F[tr],rcond=None)[0];R=F-(A@bb).astype('f4');mu=R[tr].mean(0);sd=R[tr].std(0,ddof=1);Z=(R-mu)/sd;Kc[k]=Z@Z.T
    np.savez(f'yale/K_{name}_{r}.npz',K=K,Kc=Kc if name=='dx' else 0,fold=fold)
    print(name,r,round(time.time()-t0),flush=True)
