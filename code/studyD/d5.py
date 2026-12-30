from common import *
X=np.load(H+'abide/fc.npz')['upper'].astype('f4');rng=np.random.default_rng(3);p=X.shape[1];ns=[40,60,80,100,150,200,300,400,600,800];als=[.05,.02,.01,.005,.001,.0005];M=np.zeros((2,len(als),len(ns)))
for j,n in enumerate(ns):
    for r in range(4):
        A=X[rng.choice(len(X),n,replace=False)];A=(A-A.mean(0))/(A.std(0)+1e-9);lam=np.linalg.eigvalsh((A@A.T).astype('f8'))
        for i,a in enumerate(als):
            try:M[0,i,j]+=LC.leaky_auc(n//2,n//2,a,p,lam,seed=r)/4
            except ValueError:M[0,i,j]=np.nan
    for i,a in enumerate(als):
        try:M[1,i,j]=LC.leaky_auc(n//2,n//2,a,p)
        except ValueError:M[1,i,j]=np.nan
json.dump(dict(n=ns,alpha=als,M=M.tolist()),open('d5.json','w'));print(M.round(2))
