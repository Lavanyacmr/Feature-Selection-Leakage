import numpy as np,sys,os,time,ctypes,json
sys.path.insert(0,'scripts')
from scipy.stats import rankdata
part=sys.argv[1]
def auc(s,y):
    r=rankdata(s);a=y.sum();return (r[y==1].sum()-a*(a+1)/2)/(a*(len(y)-a))
def wait(f):
    while not os.path.exists(f):time.sleep(5)
    time.sleep(2);return np.load(f)
if part.startswith('dxperm'):
    from klrtest import run
    h=int(part[-1]);m=np.load('yale/dx_meta.npz');y=m['y'];rng=np.random.default_rng(2026);P=np.stack([rng.permutation(y) for _ in range(1000)])[h::2].copy();A=np.zeros((5,len(P)))
    for r in range(5):
        k=wait(f'yale/K_dx_{r}.npz');o,_=run(k['K'],k['fold'].astype('i4'),P,np.logspace(-4,2,7),7000+r+100*h);A[r]=[auc(a,b) for a,b in zip(o,P)];print(part,r,time.ctime(),flush=True)
    np.save(f'yale/dx_null_{h}.npy',A.mean(0))
if part=='dxobs':
    from klrtest import run
    m=np.load('yale/dx_meta.npz');y=m['y'];S=[];Sc=[];ch=[]
    for r in range(20):
        k=wait(f'yale/K_dx_{r}.npz');fo=k['fold'].astype('i4');o,c=run(k['K'],fo,y[None].copy(),np.logspace(-4,2,7),7000+r);S.append(o[0]);ch.append(c[0]);o,_=run(k['Kc'],fo,y[None].copy(),np.logspace(-4,2,7),7000+r);Sc.append(o[0])
    np.savez('yale/dx_obs.npz',S=S,Sc=Sc,ch=ch)
if part=='sev':
    m=np.load('yale/sev_meta.npz');y=m['y'];C=m['cov'];n=len(y);al=np.logspace(-2,5,15);rng=np.random.default_rng(2026)
    Pm=np.stack([np.arange(n)]+[rng.permutation(n) for _ in range(1000)]);out=[];Pobs=[];Oobs=[]
    for r in range(20):
        k=wait(f'yale/K_sev_{r}.npz');K=k['K'].astype('f8');fo=k['fold'];idx=Pm if r<5 else Pm[:1];Pr=np.zeros((len(idx),n));Ob=np.zeros((len(idx),n))
        for f in range(10):
            tr=np.where(fo!=f)[0];te=np.where(fo==f)[0];Kt=K[f][np.ix_(tr,tr)]
            Rtr=np.zeros((len(idx),len(tr)));Rte=np.zeros((len(idx),len(te)))
            for q,pm in enumerate(idx):
                A=np.c_[np.ones(n),C[pm]];b=np.linalg.lstsq(A[tr],y[pm][tr],rcond=None)[0];z=y[pm]-A@b;Rtr[q]=z[tr];Rte[q]=z[te]
            inn=np.random.RandomState(101000+r).permutation(len(tr))%5;err=np.zeros((len(idx),15))
            for h in range(5):
                a=np.where(inn!=h)[0];b=np.where(inn==h)[0];Kaa=Kt[np.ix_(a,a)];Kba=Kt[np.ix_(b,a)];cm=Kaa.mean(0);gm=cm.mean();Kc=Kaa-cm-cm[:,None]+gm;Kb=Kba-cm-Kba.mean(1)[:,None]+gm
                s,V=np.linalg.eigh(Kc);mu=Rtr[:,a].mean(1,keepdims=True);pj=(Rtr[:,a]-mu)@V;KV=Kb@V
                for j,l in enumerate(al): err[:,j]+=((mu+(pj/(s+l))@KV.T-Rtr[:,b])**2).sum(1)
            best=err.argmin(1);s,V=np.linalg.eigh(Kt);mu=Rtr.mean(1,keepdims=True);pj=(Rtr-mu)@V;KV=K[f][np.ix_(te,tr)]@V
            Pr[:,te]=mu+(pj/(s+al[best][:,None]))@KV.T;Ob[:,te]=Rte
        rr=[np.corrcoef(a,b)[0,1] if a.std()>0 else 0 for a,b in zip(Pr,Ob)];out.append(rr);Pobs.append(Pr[0]);Oobs.append(Ob[0]);print('sev',r,time.ctime(),flush=True)
    np.savez('yale/sev_res.npz',obs=np.array([o[0] for o in out]),null=np.mean([o[1:] for o in out[:5]],0),P=Pobs,O=Oobs)
