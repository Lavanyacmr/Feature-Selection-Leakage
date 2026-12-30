# Issue 6: Formula 1 (independent features) against Wray et al. 2013 S1 converted to AUC
import sys;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from lib import *
import json
from scipy.stats import t as Tt
def mom(a):z=norm.ppf(1-a/2);m=2*norm.pdf(z)/a;return z,m,1+m*z
for a in(.5,.05,.01,.001,.0005):z,m,q=mom(a);print('alpha',a,'t=z %.3f  i=m %.3f  m^2 %.3f  1+i*t %.3f  ratio %.4f'%(z,m,m*m,q,m*m/q))
def f1(n,p,a):z,m,q=mom(a);return 1/(1+n*(1-q/n)/(a*p*m*m))
def wr(n,p,a):z,m,q=mom(a);Q=a*p/n*q;return Q/(1+Q)
A=lambda r2,n1,n0:norm.cdf(np.sqrt(r2/(1-r2))*(n1+n0)/np.sqrt(2*n1*n0))
D=[]
for w in('yale','abide'):
    for r in json.load(open(R+f'results/studyD/d2_{w}.json'))['rows']:
        n,p,a=r['n'],r['p'],r['alpha'];D.append((A(f1(n,p,a),n/2,n/2),r['independent'],A(wr(n,p,a),n/2,n/2),r['observed'],f1(n,p,a),wr(n,p,a)))
D=np.array(D);print('54 settings: code vs my F1',abs(D[:,0]-D[:,1]).max(),'| AUC F1 - Wray: mean abs %.5f max %.5f'%(abs(D[:,1]-D[:,2]).mean(),abs(D[:,1]-D[:,2]).max()),'| R2: max diff %.4f'%abs(D[:,4]-D[:,5]).max(),'| MAE to observed: F1 %.4f Wray %.4f'%(abs(D[:,1]-D[:,3]).mean(),abs(D[:,2]-D[:,3]).mean()))
g=np.random.default_rng(11)
for n,p,a in((200,2000,.01),(200,12880,.001),(500,1000,.01),(100,1000,.05),(800,2000,.001)):
    s=[];c=[];sa=[];ca=[];y=np.r_[np.ones(n//2),np.zeros(n//2)];yy=(y-y.mean())/y.std()
    for _ in range(150):
        X=g.standard_normal((n,p),dtype='f4');X=(X-X.mean(0))/X.std(0);r=yy@X/n;t=Tt.ppf(1-a/2,n-2);k=np.abs(r)>t/np.sqrt(n-2+t*t)
        if not k.any():continue
        for L,La,w in((s,sa,np.sign(r[k])),(c,ca,r[k])):q=X[:,k]@w;L.append(np.corrcoef(q,yy)[0,1]**2);La.append(auc(q,y))
    print(n,p,a,'R2 sign-weighted sim %.3f F1 %.3f | correlation-weighted sim %.3f Wray %.3f || AUC sign %.3f F1 %.3f | corr-weighted %.3f Wray %.3f'%(np.mean(s),f1(n,p,a),np.mean(c),wr(n,p,a),np.mean(sa),A(f1(n,p,a),n/2,n/2),np.mean(ca),A(wr(n,p,a),n/2,n/2)))
# effective number: spectral first term, average version, and M_e = 1/var(off-diagonal G)
Z,site,_,_,_=cohorts();X=(Z-Z.mean(0))/Z.std(0);n,p=X.shape;G=X@X.T/p;off=~np.eye(n,dtype=bool);K=(G**2).sum()/n**2
print('three cohorts: 1/mean sq feature corr (incl diagonal) %.1f ; 1/var(G_ij) %.1f'%(1/K,1/G[off].var()))
