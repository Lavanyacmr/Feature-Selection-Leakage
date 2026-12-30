# OLD FORMULA 2: this file uses an earlier version of the harmonisation formula. The current version is in code/revision/ (see README.md).
import json,sys,numpy as np
sys.argv=['x'];exec(open('scripts/harm2.py').read().rsplit("if __name__=='__main__'",1)[0])
rng=np.random.default_rng(3);ns=[40]*8;site=np.repeat(np.arange(8),40);pp=np.mean([pes((rng.standard_normal((320,4000),dtype='f4')+(rng.standard_normal((8,4000))*.4).astype('f4')[site]),site,8) for _ in range(4)],0);print('pe',pp)
R=json.load(open('yale/harm2_sim.json'));D=dict(DES)
for r in R:
    pi=[round(40*q)/40 for q in D[r['design']]];om=np.full(8,r['omega'])
    r.update(th_mean_only=round(theory2(ns,pi,pp[0],0,om,True),3),th_full=round(theory2(ns,pi,pp[0],r['c'],om),3),th_ridge=round(theory2(ns,pi,pp[1],r['c'],om),3));print(r['design'],'mean-only',r['th_mean_only'],r['ob_mean_only'],'| full',r['th_full'],r['ob_full'],'| ridge',r['th_ridge'],r['ob_ridge'])
json.dump(R,open('yale/harm2_sim.json','w'),indent=1)
