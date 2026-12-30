# v5.0: recalculates Table 5, Table S3, Table S6 and Figure 4 with the full harmonisation formula.
# Uses only stored c, omega, p_e and observed AUC. No study is rerun and no stored file is changed.
import sys,os,json;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *
from scipy.optimize import brentq
OUT=sys.argv[1]
def full(ns,pi,pe,c,cov=True):
    o=[]
    for t in range(len(ns)):
        S,T,D=parts(ns,pi,t);k=1-c;B=S+c*T;V=B*B/D+(2*B*k*T/D if cov else 0)+k*k*T;o.append(norm.cdf((B+c*k*T)*np.sqrt(pe)/(D*k*np.sqrt(2*V))))
    return float(np.mean(o))
s=open(R+'code/studyD/harmonisation_corrected.py').read();N0={};exec(s[s.index('B={'):s.index('L=lambda')],N0);A=json.load(open(R+'results/studyA_harmonisation/harm_audit.json'))
cfg={'sim':(N0['B'],[40]*8,4170.6,4106.9,4000),'abide':(N0['B'],[40]*8,49.3,1043.3,12880),'five':(N0['F'],[120,70,55,50,40],49.3,1054.3,12880),'twelve':(N0['T'],[24]*12,57.6,1059.1,12880)};rows=[]
for r in A:
    D,ns,pm,pr,p=cfg[r['data']];n=np.array(ns);pi=np.round(n*np.array(D[r['design']]))/n;c=ce(ns,pi,r['c'],r['omega'])
    for clf,pe,ob,old in(('mean difference',pm,r['ob_full'],r['new_full']),('ridge',pr,r['ob_ridge'],r['new_ridge'])):
        rows.append(dict(data=r['data'],design=r['design'],share_range=[float(pi.min()),float(pi.max())],clf=clf,c_e=float(c),observed=ob,v46=old,full=full(ns,pi,pe,c),no_cov=full(ns,pi,pe,c,False),no_var=full(ns,pi,pe,0.),independent=full(ns,pi,p,c)))
for r in rows:print(r['data'],r['design'],r['clf'],' '.join('%s %.4f'%(k,r[k]) for k in('observed','v46','full')))
S3={}
for clf in('mean difference','ridge'):
    for g in('sim','abide'):
        q=[r for r in rows if r['clf']==clf and (r['data']=='sim')==(g=='sim')];S3[clf+', '+g]={k:dict(mae=float(np.mean([abs(r[k]-r['observed']) for r in q])),max=float(max(abs(r[k]-r['observed']) for r in q)),bias=float(np.mean([r[k]-r['observed'] for r in q]))) for k in('v46','full','no_cov','no_var','independent')};print(clf,g,{k:'%.4f max %.3f bias %+.4f'%(v['mae'],v['max'],v['bias']) for k,v in S3[clf+', '+g].items()})
print('largest change v4.6 to v5.0',max(abs(r['full']-r['v46']) for r in rows))
ns=[66,43,23];pi=[46/66,25/43,12/23];S6=[]
for r in json.load(open(R+'results/studyE/e2.json')):
    d=dict(sites=r['sites'],c_e=r['c_e'])
    for k in('md','ri'):pe=brentq(lambda p:pred('pub',ns,pi,p,r['c_e']).mean()-r[k+'_pred'],1e-3,1e6);d.update({k+'_pe':pe,k+'_v46':r[k+'_pred'],k+'_full':full(ns,pi,pe,r['c_e']),k+'_obs':r[k+'_obs']})
    S6.append(d);print(d['sites'],'md %.3f / %.3f ridge %.3f / %.3f'%(d['md_full'],d['md_obs'],d['ri_full'],d['ri_obs']))
m={k:float(np.mean([d[k] for d in S6])) for k in('md_full','md_obs','ri_full','ri_obs')};print('average',m,'MAE',[float(np.mean([abs(d[k+'_full']-d[k+'_obs']) for d in S6])) for k in('md','ri')])
three=json.load(open(os.path.join(OUT,'three_cohort_checks.json')))['A real data, real ComBat'];T={k:dict(full=three[k]['full'],v46=three[k]['pub'],observed=three[k]['obs'],se=three[k]['se'],pe=float(np.mean(three[k]['pe']))) for k in('md','ridge')}
for k in T:T[k]['no_var']=full(ns,pi,T[k]['pe'],0.)
print('three cohorts',T);json.dump(dict(layouts=rows,TableS3=S3,TableS6=S6,TableS6_average=m,three_cohorts=T),open(os.path.join(OUT,'formula2_v5.json'),'w'),indent=1)
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'});Bc,O,G='#1f5fa8','#d1711a','#7a7a7a'
f,ax=plt.subplots(1,2,figsize=(8.6,4),sharey=True)
for a,clf,t in((ax[0],'mean difference','Mean-difference classifier'),(ax[1],'ridge','Ridge classifier')):
    for D,c,mk,l in((('sim',),G,'s','Simulated, independent'),(('abide',),Bc,'o','ABIDE, 8 sites'),(('five','twelve'),O,'^','ABIDE, new layouts')):q=[r for r in rows if r['clf']==clf and r['data'] in D];a.scatter([r['full'] for r in q],[r['observed'] for r in q],c=c,marker=mk,s=38,label=l)
    a.plot([.45,.95],[.45,.95],'k:',lw=.8);a.set_title(t);a.set_xlabel('Predicted AUC')
ax[0].set_ylabel('Observed AUC');ax[0].legend(frameon=False,fontsize=8.5);plt.tight_layout();plt.savefig(os.path.join(OUT,'fig2_new.png'),dpi=200)
