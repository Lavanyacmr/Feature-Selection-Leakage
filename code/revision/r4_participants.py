# Table S14 details from yale_info.csv and ds005917 participants.tsv, and size of the sex-label error in the positive control.
import sys,os,json,numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
yale,moa,OUT=sys.argv[1:4];R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')+'/'
auc=lambda s,y:(rankdata(s)[y==1].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(len(y)-y.sum()))
I=pd.read_csv(yale,index_col=0);d=np.load(R+'results/studyB_yale/dx_meta.npz');q=I.loc[[str(i) for i in d['ids']]];o={}
assert abs(q.fd_mean.values-d['cov'][:,2]).max()<1e-9
for g,n in((1,'patients'),(0,'controls')):o[n]=dict(scanner=q.scanner[d['y']==g].value_counts().to_dict(),volumes=q.n_volumes[d['y']==g].value_counts().to_dict())
v=I.loc[[str(i) for i in np.load(R+'results/studyB_yale/sev_meta.npz')['ids']]];o['severity']=dict(scanner=v.scanner.value_counts().to_dict(),volumes=v.n_volumes.value_counts().to_dict())
P=pd.read_csv(moa,sep='\t').set_index('participant_id');c=pd.read_csv(R+'results/studyC/studyC_sample.csv');m=c[c.cohort=='ds005917'];o['ds005917_sex']={n:P.sex.reindex(m['sub'][m.dx==g]).fillna('missing').value_counts().to_dict() for g,n in((1,'patients'),(0,'controls'))}
a=json.load(open(R+'results/studyC/controls_and_A1.json'))['control_sex_auc_test_on_ds002748_ds005917'][1];w=a*25*18;o['sex_auc_ds005917']=dict(stored=a,possible_range_without_missing_person=[(w-25)/(25*17),w/(25*17)])
# rough size of the effect with Fisher-z features (the original check used tangent-space features, whose input is not in the package)
z=np.load(R+'results/studyC/three_cohorts_fisherz.npz');Z=z['Z'].astype(float);site=z['site'];G=pd.read_csv(R+'code/laptop_job2/participants.tsv',sep='\t').set_index('participant_id');s=np.array([G.gender[u]=='f' if k=='ds002748' else (P.sex[u]=='F' if k=='ds005917' else False) for k,u in zip(c.cohort,c['sub'])]).astype(float);miss=(c['sub']=='sub-MOA323').values
def run(drop):
    r=[]
    for k in(0,1):
        tr,te=(site==1-k)&~(miss&drop),(site==k)&~(miss&drop);f=lambda u:(Z[u]-Z[u].mean(0))/Z[u].std(0);r.append(round(float(auc(LogisticRegression(C=1e-3,max_iter=5000).fit(f(tr),s[tr]).decision_function(f(te)),s[te])),3))
    return r
o['fisherz_illustration']=dict(as_coded=run(False),person_left_out=run(True));print(json.dumps(o,indent=1));json.dump(o,open(OUT,'w'),indent=1)
