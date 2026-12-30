# Extra checks: (i) slope of both expressions by layout; (ii) exact link Formula 1 (independent) = Wray odds x kappa/(1-mu2); (iii) largest F1-Wray gaps
import sys;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from lib import *
import json
h=1e-6;L={'equal 1/2':[.5]*8,'0.20-0.60':[.2,.3,.4,.5,.6,.3,.4,.5],'0.15-0.85':[.15,.25,.35,.45,.55,.65,.75,.85]}
for nm,ns,pi in[(k,[40]*8,v) for k,v in L.items()]+[('three cohorts',[66,43,23],[46/66,25/43,12/23])]:
    q=[parts(ns,pi,t) for t in range(len(ns))];print(nm,'S',np.round([a[0] for a in q],2),'D_tr',np.round([a[1] for a in q],1),'D %.1f'%q[0][2],'slope pub %.3f full %.3f'%tuple(np.mean([(arg(k,*a,1.,h)-arg(k,*a,1.,-h))/(2*h) for a in q]) for k in('pub','full')))
rows=[]
for w in('yale','abide'):
    for r in json.load(open(R+f'results/studyD/d2_{w}.json'))['rows']:
        n,p,a=r['n'],r['p'],r['alpha'];z=norm.ppf(1-a/2);m=2*norm.pdf(z)/a;mu=(1+m*z)/n;o1=a*p*m*m/(n*(1-mu));ow=a*p*mu;assert abs(o1-ow*(m*m/(1+m*z))/(1-mu))<1e-9
        A=lambda o:norm.cdf(np.sqrt(2*o));rows.append((A(o1)-A(ow),n,p,a,A(o1),A(ow)))
rows.sort(key=lambda x:-abs(x[0]));[print('gap %.4f n %d p %d alpha %.3f F1 %.3f Wray %.3f'%r) for r in rows[:4]];print('settings with gap < 0.005:',sum(abs(r[0])<.005 for r in rows),'of',len(rows))
# effective number identity: p_e (M=I) equals 1/var(G_ij) once the mean diagonal is 1
Z,site,_,_,_=cohorts();E=Z-np.array([Z[site==k].mean(0) for k in range(3)])[site]
for s in range(3):
    tr=site!=s;Q=E[~tr]/E[tr].std(0);n=len(Q);off=~np.eye(n,dtype=bool);G=Q@Q.T/Q.shape[1];G/=np.diag(G).mean()-G[off].mean();print('cohort',s,'p_e %.0f'%pes_site(Z,site,3)[0][s],'1/var(G_ij) %.0f'%(1/G[off].var()))
