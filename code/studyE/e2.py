# OLD FORMULA 2: this file uses an earlier version of the harmonisation formula. The current version is in code/revision/ (see README.md).
import sys;sys.path.insert(0,'/path/to/project/d4')
from common import *
sys.argv=['x'];os.chdir('/path/to/project');exec(open('scripts/harm2.py').read().rsplit("if __name__=='__main__'",1)[0]);s=open('d4/d3.py').read();exec(s[s.index('def th(ns'):s.index("s=open")])
X0=np.load('abide/fc.npz')['upper'].astype('f4');info=pd.read_csv('abide/info.csv');P={k:np.where(info.SITE_ID==k)[0] for k in info.SITE_ID.unique()};rng=np.random.default_rng(1200);ns=np.array([66,43,23]);n1=[46,25,12];site=np.repeat([0,1,2],ns);pi=[a/b for a,b in zip(n1,ns)];out=[]
for T in range(10):
    a=rng.choice([k for k in P if len(P[k])>=66]);b=rng.choice([k for k in P if len(P[k])>=43 and k!=a]);c=rng.choice([k for k in P if len(P[k])>=23 and k not in(a,b)]);X=X0[np.concatenate([rng.choice(P[k],m,replace=False) for k,m in zip((a,b,c),ns)])];pp=pes(X,site,3);md=[];ri=[];cs=[];om=[]
    for i in range(30):
        y=np.concatenate([rng.permutation(np.r_[np.ones(q),np.zeros(m-q)]) for q,m in zip(n1,ns)]);f,_,cc,w=fitc(X,site,3,y);cs.append(cc);om.append(w);md.append(within(f,y,site,3,meandiff));ri.append(within(f,y,site,3,ridge))
    cc=np.mean(cs);w=np.mean(om,0);d=dict(sites=[str(a),str(b),str(c)],c=float(cc),c_e=float(cc+np.mean(w/ns*(1-ns*np.array(pi)*(1-np.array(pi))/sum(ns*np.array(pi)*(1-np.array(pi)))))),md_obs=float(np.mean(md)),md_pred=th(ns,pi,pp[0],cc,w),ri_obs=float(np.mean(ri)),ri_pred=th(ns,pi,pp[1],cc,w),se=[float(np.std(v)/30**.5) for v in(md,ri)]);out.append(d);print({k:round(v,3) if isinstance(v,float) else v for k,v in d.items()},flush=True);json.dump(out,open('e5/e2.json','w'),indent=1)
