# check against scikit-learn on SIMULATED data only
import numpy as np,ctypes,time
from sklearn.linear_model import LogisticRegression
from numpy.ctypeslib import ndpointer as P
L=ctypes.CDLL('scripts/klr.so');g=np.random.default_rng(0);n=214;X=g.normal(size=(n,3000));y=(g.random(n)<.32).astype(float);X[y==1,:30]+=.5
K=np.repeat((X@X.T).astype('f4')[None],10,0).copy();fold=(np.arange(n)%10).astype('i4');Cs=np.array([1e-3]);out=np.zeros((1,n));ch=np.zeros((1,10),'i4')
def run(K,fold,Y,Cs,seed):
    out=np.zeros(Y.shape);ch=np.zeros((len(Y),10),'i4');L.run(K.ctypes.data_as(ctypes.c_void_p),K.shape[1],fold.ctypes.data_as(ctypes.c_void_p),10,Y.ctypes.data_as(ctypes.c_void_p),len(Y),Cs.ctypes.data_as(ctypes.c_void_p),len(Cs),ctypes.c_ulonglong(seed),out.ctypes.data_as(ctypes.c_void_p),ch.ctypes.data_as(ctypes.c_void_p));return out,ch
if __name__=='__main__':
    for C in(1e-4,1e-2,1e2):
        o,_=run(K,fold,y[None].copy(),np.array([C]),1);s=np.zeros(n)
        for k in range(10):
            tr=fold!=k;m=LogisticRegression(C=C,max_iter=20000,tol=1e-9).fit(X[tr],y[tr]);s[~tr]=m.decision_function(X[~tr])
        print(C,'max diff vs sklearn',np.abs(s-o[0]).max().round(5),'scale',np.abs(s).max().round(2))
    t=time.time();run(K,fold,np.repeat(y[None],4,0),np.logspace(-4,2,7),1);print('s per label vector per repeat',(time.time()-t)/4)
