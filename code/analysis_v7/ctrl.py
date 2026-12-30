import numpy as np,json,sys
sys.path.insert(0,'scripts')
from klrtest import run
from scipy.stats import rankdata,t as T
from sklearn.model_selection import KFold
def auc(s,y):
    r=rankdata(s);a=y.sum();return (r[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a))
Cs=np.logspace(-4,2,7);al=np.logspace(-2,5,15)
def ridge(K,fo,y,r):
    n=len(y);P=np.zeros(n)
    for f in range(10):
        tr=np.where(fo!=f)[0];te=np.where(fo==f)[0];Kt=K[f][np.ix_(tr,tr)].astype('f8');inn=np.random.RandomState(101000+r).permutation(len(tr))%5;e=np.zeros(15)
        for h in range(5):
            a=inn!=h;b=~a;Kaa=Kt[np.ix_(a,a)];Kba=Kt[np.ix_(b,a)];cm=Kaa.mean(0);gm=cm.mean();s,V=np.linalg.eigh(Kaa-cm-cm[:,None]+gm);Kb=Kba-cm-Kba.mean(1)[:,None]+gm;m=y[tr][a].mean();pj=V.T@(y[tr][a]-m)
            for j,l in enumerate(al):e[j]+=((m+Kb@(V@(pj/(s+l)))-y[tr][b])**2).sum()
        l=al[e.argmin()];m=y[tr].mean();P[te]=m+K[f][np.ix_(te,tr)]@np.linalg.solve(Kt+l*np.eye(len(tr)),y[tr]-m)
    return np.corrcoef(P,y)[0,1]
m=np.load('yale/sev_meta.npz');age,sex=m['cov'][:,0],m['cov'][:,1];fd=m['cov'][:,2];A=[];B=[];F=[]
for r in range(5):
    k=np.load(f'yale/K_sev_{r}.npz');fo=k['fold'].astype('i4');o,_=run(k['K'],fo,sex[None].copy(),Cs,7000+r);A.append(auc(o[0],sex));B.append(ridge(k['K'],fo,age,r));F.append(ridge(k['K'],fo,fd,r))
R=dict(control_sex_auc=np.mean(A),control_age_r=np.mean(B),control_motion_r=np.mean(F))
X=np.load('yale/yale_fc.npz')['upper'].astype('f4')
def kern(Z,r):
    n=len(Z);K=np.zeros((10,n,n),'f4');fo=np.zeros(n,'i4')
    for f,(tr,te) in enumerate(KFold(10,shuffle=True,random_state=1000+r).split(Z)):
        fo[te]=f;q=(Z-Z[tr].mean(0))/Z[tr].std(0,ddof=1);K[f]=q@q.T
    return K,fo
d=np.load('yale/dx_meta.npz');y=d['y'];Z=X[d['ix']];e=[];lk=[]
z=(Z-Z.mean(0))/Z.std(0);yy=(y-y.mean())/y.std();rr=yy@z/len(y);tc=T.ppf(.995,len(y)-2);c=tc/np.sqrt(len(y)-2+tc**2);j=np.abs(rr)>c
for r in range(5):
    K,fo=kern(Z,r);o,_=run(K,fo,y[None].copy(),Cs,7000+r);e.append(auc(o[0],y));K,fo=kern(Z[:,j],r);o,_=run(K,fo,y[None].copy(),Cs,7000+r);lk.append(auc(o[0],y))
R.update(B1_fisherz_auc=np.mean(e),B1_leaky_selection_auc=np.mean(lk),n_leaky_features=int(j.sum()),expected_by_chance=.01*Z.shape[1])
s=m['y'];res=s-np.c_[np.ones(len(s)),m['cov']]@np.linalg.lstsq(np.c_[np.ones(len(s)),m['cov']],s,rcond=None)[0]
R['B2_fisherz_r']=np.mean([ridge(*kern(X[m['ix']],r),res,r) for r in range(5)])
R={k:round(float(v),3) for k,v in R.items()};print(R);json.dump(R,open('yale/studyB_controls.json','w'),indent=1)
