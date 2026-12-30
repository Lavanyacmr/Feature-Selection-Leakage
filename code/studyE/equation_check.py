from common import *
s=open('d3.py').read();exec(s[s.index('def th(ns'):s.index("s=open")])
rng=np.random.default_rng(2024)
print('1. selected-correlation moments (z,m,mu2): simulated / formula')
for a in(.05,.01,.001):
    Zs=rng.standard_normal(20_000_000);z=norm.ppf(1-a/2);w=np.abs(Zs[np.abs(Zs)>z]);print(a,'m %.3f / %.3f'%(w.mean(),2*norm.pdf(z)/a),' n*mu2 %.3f / %.3f'%((w**2).mean(),1+2*z*norm.pdf(z)/a))
print('2-4. independent features, unequal groups: simulated AUC / formula (both versions)')
for n1,n0,p,a in((100,100,1000,.01),(60,140,1000,.01),(40,160,2000,.05),(300,100,500,.01)):
    n=n1+n0;y=np.r_[np.ones(n1),np.zeros(n0)];o=[];f=[]
    for i in range(200):
        A=rng.standard_normal((n,p));A=(A-A.mean(0))/A.std(0);r=(y-y.mean())/y.std()@A/n;t=Tt.ppf(1-a/2,n-2);w=np.sign(r)*(abs(r)>t/np.sqrt(n-2+t*t))
        if w.any():o.append(auc(A@w,y))
        if i<3:f.append(LC.leaky_auc(n1,n0,a,p,np.linalg.eigvalsh(A@A.T),seed=i))
    print(n1,n0,p,a,'%.3f (se %.3f) / indep %.3f corr %.3f'%(np.mean(o),np.std(o)/len(o)**.5,LC.leaky_auc(n1,n0,a,p),np.mean(f)))
def th2(ns,pi,pe,c,om):   # keeps all orders in c_e: B in the variance, scaled training contrast and test noise
    ns=np.array(ns,float);pi=np.array(pi);Ds=ns*pi*(1-pi);D=Ds.sum();c=c+np.mean(om/ns*(1-Ds/D));o=[]
    for t in range(len(ns)):
        m=np.arange(len(ns))!=t;n,q=ns[m],pi[m];pb=(n*q).sum()/n.sum();S=(n*(q-pb)*q).sum();Dt=Ds[m].sum();B=S+c*Dt;k=1-c
        V=B*B/D+2*B*k*Dt/D+k*k*Dt;o.append(norm.cdf((B+c*k*Dt)/D*np.sqrt(pe)/(k*np.sqrt(2*V))))
    return float(np.mean(o))
s=open(H+'scripts/audit.py').read();N0={};exec(s[s.index('B={'):s.index('L=lambda')],N0);R=json.load(open(H+'yale/harm_audit.json'))
cfg={'sim':(N0['B'],[40]*8,4170.6,4106.9),'abide':(N0['B'],[40]*8,49.3,1043.3),'five':(N0['F'],[120,70,55,50,40],49.3,1054.3),'twelve':(N0['T'],[24]*12,57.6,1059.1)}
print('5-7. formula 2: observed / as written / all orders in c_e');E={}
for r in R:
    D,ns,pm,pr=cfg[r['data']];n=np.array(ns);pi=np.round(n*np.array(D[r['design']]))/n
    for clf,pe,ob in(('md',pm,r['ob_full']),('ridge',pr,r['ob_ridge'])):
        a,b=th(ns,pi,pe,r['c'],r['omega']),th2(ns,pi,pe,r['c'],r['omega']);E.setdefault((clf,'sim' if r['data']=='sim' else 'abide'),[]).append((a-ob,b-ob))
for k,v in E.items():v=np.array(v);print(k,'mean abs error as written %.4f, all orders %.4f; max %.3f, %.3f'%(*abs(v).mean(0),*abs(v).max(0)))
_h=sys.argv;sys.argv=['x'];os.chdir('/path/to/project');exec(open('scripts/harm2.py').read().rsplit("if __name__=='__main__'",1)[0]);exec(s and open('d4/d3.py').read()[open('d4/d3.py').read().index('def th(ns'):open('d4/d3.py').read().index("s=open")])
Z,site,y,age,fd=cohorts();pp=pes(Z,site,3);a2=json.load(open('d4/a2_check.json'));oms=[]
for i in range(20):
    b=y.copy()
    for k in range(3):j=np.where(site==k)[0];b[j]=rng.permutation(y[j])
    oms.append(fitc(Z,site,3,b)[3])
om=np.mean(oms,0);ns=np.bincount(site);print('three cohorts: raw c %.3f, c_e %.3f'%(a2['c'],a2['c']+np.mean(om/ns*(1-0))))
for k,pe in(('mean_difference',pp[0]),('ridge',pp[1])):print(k,'observed %.3f as written %.3f all orders %.3f'%(a2[k]['observed'],th(ns,a2['shares'],pe,a2['c'],om),th2(ns,a2['shares'],pe,a2['c'],om)))
