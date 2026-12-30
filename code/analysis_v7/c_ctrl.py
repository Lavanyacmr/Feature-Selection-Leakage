import sys,io,contextlib,numpy as np,pandas as pd,json
src=open('scripts/studyC.py').read();src=src[:src.index("C=LW();Lg=logm(C)")]
with contextlib.redirect_stdout(io.StringIO()):exec(src)
C=LW();Lg=logm(C);out={}
# control 1: sex (ds002748 and ds005917 only), train on one cohort, test on the other
sx=np.full(n,np.nan)
for c in('ds002748','ds005917'):
    G=pd.read_csv(f'x_on/{c}/participants.tsv',sep='\t').set_index('participant_id');col='gender' if 'gender' in G else 'sex';m=(q.cohort==c).values;sx[m]=[float(str(G[col][s]).lower()[0]=='f') for s in q['sub'][m]]
from sklearn.linear_model import LogisticRegression
a=[]
for k in(0,1):
    tr=(fo==1-k);te=(fo==k);T=tang(C,tr,Lg);X=T.copy();
    for u in(tr,te):X[u]=(T[u]-T[u].mean(0))/T[u].std(0)
    a.append(auc(LogisticRegression(C=1e-3,max_iter=5000).fit(X[tr],sx[tr]).decision_function(X[te]),sx[te]))
out['control_sex_auc_test_on_ds002748_ds005917']=a;out['sex_n']={c:[int(np.nansum(sx[fo==k]==1)),int(np.nansum(sx[fo==k]==0))] for k,c in enumerate(coh[:2])}
# control 2: same person, first half against second half of the scan
def half(h):
    Z_=[]
    for c,s in zip(q.cohort,q['sub']):
        x=np.loadtxt(f'c3/{c}/{s}/{s}_ROISignals_dosenbach160.csv',delimiter=',');m=len(x)//2;x=x[:m] if h==0 else x[m:];Z_.append(np.corrcoef(x.T)[iu])
    Z_=np.nan_to_num(np.array(Z_));Z_-=np.array([Z_[fo==k].mean(0) for k in range(3)])[fo];Z_-=Z_.mean(1,keepdims=True);return Z_/np.linalg.norm(Z_,axis=1,keepdims=True)
M=half(0)@half(1).T;out['fingerprint_identification']=float((M.argmax(1)==np.arange(n)).mean());out['fingerprint_chance']=1/n
# formula A1 on unseen data
exec(open('scripts/spec.py').read().split("if __name__=='__main__'")[0]);rng=np.random.default_rng(4)
def pick(A,y):m=len(y);z=(A-A.mean(0))/A.std(0);r=((y-y.mean())/y.std())@z/m;t=Tt.ppf(.995,m-2);return np.abs(r)>t/np.sqrt(m-2+t*t)
def leak(X,y,al):
    A=(X-X.mean(0))/X.std(0);m=len(y);r=((y-y.mean())/y.std())@A/m;t=Tt.ppf(1-al/2,m-2);w=np.sign(r)*(np.abs(r)>t/np.sqrt(m-2+t*t));return auc(A@w,y) if w.any() else np.nan
def test(X,n1,n0,al,R=100):
    v=[];b=np.r_[np.ones(n1),np.zeros(n0)]
    for _ in range(R):i=rng.choice(len(X),n1+n0,replace=False);v.append(leak(X[i],b,al))
    e=[]
    for _ in range(5):i=rng.choice(len(X),n1+n0,replace=False);A=(X[i]-X[i].mean(0))/X[i].std(0);e.append(spectral(np.clip(np.linalg.eigvalsh(A@A.T),0,None),n1,n0,al,X.shape[1],rng))
    return dict(n1=n1,n0=n0,alpha=al,predicted=round(float(np.mean(e)),3),observed=round(float(np.nanmean(v)),3),se=round(float(np.nanstd(v)/np.sqrt(R)),3))
r1=Z[fo==0];out['A1_ds002748_random_labels']=[test(r1,30,30,a) for a in(.05,.01,.001)];out['A1_three_cohorts_random_labels']=[test(Z,60,60,a) for a in(.05,.01,.001)]
Y=np.load('yale/yale_fc.npz')['upper'].astype('f4')[np.load('yale/dx_meta.npz')['ix']];yd=np.load('yale/dx_meta.npz')['y'];rr=[]
for nm,X,b in(('Yale',Y,yd),('three cohorts',Z,y)):
    A=(X-X.mean(0))/X.std(0);rr.append(dict(data=nm,predicted=round(float(spectral(np.clip(np.linalg.eigvalsh((A@A.T).astype('f8')),0,None),int(b.sum()),int((1-b).sum()),.01,X.shape[1],rng)),3),real_diagnosis_leaky_score=round(auc(A@(np.sign(((b-b.mean())@A))*pick(X,b)),b),3)))
out['A1_against_real_diagnosis']=rr;json.dump(out,open('c3/controls_and_A1.json','w'),indent=1,default=float);print(json.dumps(out,indent=1,default=float))
