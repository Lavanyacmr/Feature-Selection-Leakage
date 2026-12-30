# Issue 1: published vs full formula for all stored layouts, from stored c, omega and p_e. No study is rerun.
import sys;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from lib import *
import json
from scipy.optimize import brentq
s=open(R+'code/studyD/harmonisation_corrected.py').read();N0={};exec(s[s.index('B={'):s.index('L=lambda')],N0);A=json.load(open(R+'results/studyA_harmonisation/harm_audit.json'))
cfg={'sim':(N0['B'],[40]*8,4170.6,4106.9),'abide':(N0['B'],[40]*8,49.3,1043.3),'five':(N0['F'],[120,70,55,50,40],49.3,1054.3),'twelve':(N0['T'],[24]*12,57.6,1059.1)};Er={}
for r in A:
    D,ns,pm,pr=cfg[r['data']];n=np.array(ns);pi=np.round(n*np.array(D[r['design']]))/n;c=ce(ns,pi,r['c'],r['omega']);row=[]
    for clf,pe,ob,st in(('md',pm,r['ob_full'],r['new_full']),('ridge',pr,r['ob_ridge'],r['new_ridge'])):
        a,b=pred('pub',ns,pi,pe,c).mean(),pred('full',ns,pi,pe,c).mean();assert abs(a-st)<1e-6;row.append('%s pub %.3f full %.3f obs %.3f'%(clf,a,b,ob));Er.setdefault((clf,'sim' if r['data']=='sim' else 'abide'),[]).append((a-ob,b-ob))
    print(r['data'],r['design'],'c_e %.4f'%c,' | '.join(row))
for k,v in Er.items():v=np.array(v);print(k,'MAE pub %.4f full %.4f max pub %.3f full %.3f'%(*abs(v).mean(0),*abs(v).max(0)))
ns=[66,43,23];pi=[46/66,25/43,12/23];M=[]
for r in json.load(open(R+'results/studyE/e2.json')):
    o=[]
    for k in('md','ri'):
        pe=brentq(lambda p:pred('pub',ns,pi,p,r['c_e']).mean()-r[k+'_pred'],1e-3,1e6);o+=[pe,r[k+'_pred'],pred('full',ns,pi,pe,r['c_e']).mean(),r[k+'_obs']]
    M.append(o);print('E2',r['sites'],'c_e %.3f'%r['c_e'],np.round(o,3))
M=np.array(M);print('E2 mean',M.mean(0).round(3),'MAE md pub/full',abs(M[:,1]-M[:,3]).mean().round(4),abs(M[:,2]-M[:,3]).mean().round(4),'ridge',abs(M[:,5]-M[:,7]).mean().round(4),abs(M[:,6]-M[:,7]).mean().round(4))
