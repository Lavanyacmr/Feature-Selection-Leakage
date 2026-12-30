# OLD FORMULA 2: this file uses an earlier version of the harmonisation formula. The current version is in code/revision/ (see README.md).
# A2 on NEW site layouts, formula fixed beforehand
import sys,json,numpy as np,pandas as pd
which=sys.argv[1];sys.argv=['x'];exec(open('scripts/harm2.py').read().rsplit("if __name__=='__main__'",1)[0])
rng=np.random.default_rng(77+len(which));Xa=np.load('abide/fc.npz')['upper'].astype('f4');info=pd.read_csv('abide/info.csv')
if which=='five':sites=['NYU','UM_1','USM','UCLA_1','PITT'];ns=[120,70,55,50,40];DES=[('five sites, unequal sizes, moderate',[.25,.45,.35,.55,.40]),('five sites, unequal sizes, strong',[.20,.75,.35,.60,.85])]
else:sites=[s for s,c in info.SITE_ID.value_counts().items()][:12];ns=[24]*12;DES=[('twelve small sites, moderate',[.25,.33,.42,.50,.58,.33,.42,.50,.25,.33,.42,.58]),('twelve small sites, strong',[.17,.25,.33,.42,.50,.58,.67,.75,.83,.21,.38,.71])]
pools=[np.where(info.SITE_ID==s)[0] for s in sites];print([len(p) for p in pools]);r=go(lambda:Xa[np.concatenate([rng.choice(q,k,replace=False) for q,k in zip(pools,ns)])],ns,rng,20,which);json.dump(r,open(f'yale/harm3_{which}.json','w'),indent=1)
