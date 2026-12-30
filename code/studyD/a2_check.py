# OLD FORMULA 2: this file uses an earlier version of the harmonisation formula. The current version is in code/revision/ (see README.md).
# unplanned: does formula 2 predict the below-chance direction in the three cohorts? No feature selection, random labels within cohort.
import sys;sys.path.insert(0,'d4')
from common import *
sys.argv=['x'];exec(open('scripts/harm2.py').read().rsplit("if __name__=='__main__'",1)[0])
s=open('d4/d3.py').read();exec(s[s.index('def th(ns'):s.index("s=open")])
Z,site,y,age,fd=cohorts();ns=np.bincount(site);pi=[y[site==k].mean() for k in range(3)];pp=pes(Z,site,3);rng=np.random.default_rng(78);o={'md':[],'ri':[]};cs=[];om=[]
for i in range(150):
    b=y.copy()
    for k in range(3):j=np.where(site==k)[0];b[j]=rng.permutation(y[j])
    f,m,c,w=fitc(Z,site,3,b);cs.append(c);om.append(w);o['md'].append(within(f,b,site,3,meandiff));o['ri'].append(within(f,b,site,3,ridge))
c=np.mean(cs);om=np.mean(om,0);r=dict(shares=pi,c=c,mean_difference=dict(predicted=th(ns,pi,pp[0],c,om),observed=np.mean(o['md']),se=np.std(o['md'])/150**.5),ridge=dict(predicted=th(ns,pi,pp[1],c,om),observed=np.mean(o['ri']),se=np.std(o['ri'])/150**.5))
r=json.loads(json.dumps(r,default=float));print(json.dumps(r,indent=1));json.dump(r,open('d4/a2_check.json','w'),indent=1)
