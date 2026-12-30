# Cross-cohort sex check of Study C (code/analysis_v7/c_ctrl.py), same settings: (a) exactly as coded, (b) without the one person whose sex is not recorded.
# python r6_sex_check.py ds002748_signals.zip ds005917_signals.zip ds005917_participants.tsv output.json
import sys,os,io,json,zipfile,numpy as np,pandas as pd
from sklearn.covariance import ledoit_wolf
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
z2,z5,moa,OUT=sys.argv[1:5];R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')+'/';N=160;iu=np.triu_indices(N,1)
def auc(s,y):r=rankdata(s);a=y.sum();return (r[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a))
c=pd.read_csv(R+'results/studyC/studyC_sample.csv');q=c[c.cohort!='ds006731'].reset_index(drop=True);fo=(q.cohort=='ds005917').values.astype(int);C=[]
Zs={0:zipfile.ZipFile(z2),1:zipfile.ZipFile(z5)};M={k:{n.replace('\\','/').split('/')[-1].split('_')[0]:n for n in z.namelist() if n.endswith('.csv')} for k,z in Zs.items()}
for k,s in zip(fo,q['sub']):
    x=np.loadtxt(io.BytesIO(Zs[k].read(M[k][s])),delimiter=',');x=(x-x.mean(0))/x.std(0);v,_=ledoit_wolf(x);d=np.sqrt(np.diag(v));C.append(v/np.outer(d,d))
C=np.array(C)
def logm(C):w,V=np.linalg.eigh(C);return (V*np.log(np.clip(w,1e-12,None))[:,None,:])@V.transpose(0,2,1)
Lg=logm(C)
def tang(tr):
    s,Q=np.linalg.eigh(Lg[tr].mean(0));W=(Q*np.exp(-s/2))@Q.T;T=logm(W@C@W);d=np.arange(N);return np.c_[T[:,d,d],np.sqrt(2)*T[:,iu[0],iu[1]]]
g=pd.read_csv(R+'code/laptop_job2/participants.tsv',sep='\t').set_index('participant_id').gender;p=pd.read_csv(moa,sep='\t').set_index('participant_id').sex
raw=[g[s] if k==0 else p[s] for k,s in zip(fo,q['sub'])];sx=np.array([float(str(v).lower()[0]=='f') for v in raw]);miss=np.array([pd.isna(v) for v in raw]);print('sex not recorded:',list(q['sub'][miss]))
def run(keep,ci=False):
    o=[]
    for k in(0,1):
        tr=(fo==1-k)&keep;te=(fo==k)&keep;T=tang(tr);X=T.copy()
        for u in(tr,te):X[u]=(T[u]-T[u].mean(0))/T[u].std(0)
        s=LogisticRegression(C=1e-3,max_iter=5000).fit(X[tr],sx[tr]).decision_function(X[te]);y=sx[te];r=dict(test='ds005917' if k else 'ds002748',auc=float(auc(s,y)),women=int(y.sum()),men=int((1-y).sum()))
        if ci:
            rng=np.random.default_rng(5);a,b=np.where(y==1)[0],np.where(y==0)[0];B=[auc(s[i],y[i]) for i in(np.r_[rng.choice(a,len(a)),rng.choice(b,len(b))] for _ in range(2000))];r['ci95']=np.percentile(B,[2.5,97.5]).tolist()
        o.append(r)
    return o
stored=json.load(open(R+'results/studyC/controls_and_A1.json'))['control_sex_auc_test_on_ds002748_ds005917'];a=run(np.ones(len(q),bool));b=run(~miss,True)
out=dict(stored=stored,as_coded=a,corrected=b,left_out=list(q['sub'][miss]));print(json.dumps(out,indent=1));json.dump(out,open(OUT,'w'),indent=1)
