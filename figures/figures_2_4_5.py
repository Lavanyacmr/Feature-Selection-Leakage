import json,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'});B,O,G='#1f5fa8','#d1711a','#7a7a7a';H='/path/to/project/'
Y=json.load(open(H+'yale/studyA_yale.json'));A=json.load(open(H+'yale/studyA_abide.json'));C=json.load(open(H+'c3/controls_and_A1.json'))
f,ax=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
for a,D,t in((ax[0],Y,'Yale'),(ax[1],A,'ABIDE')):
    d=sorted([r for r in D if r['alpha']==.01 and r['n1']==r['n0']],key=lambda r:r['n1']);x=[2*r['n1'] for r in d]
    a.plot(x,[r['formula_independent'] for r in d],'--',c=G,label='Formula, independent features');a.plot(x,[r['formula_spectral'] for r in d],'-',c=B,label='Formula, correlated features');a.errorbar(x,[r['observed'] for r in d],[r['sd'] for r in d],fmt='o',c=O,capsize=3,label='Observed (mean, SD)');a.axhline(.5,c='k',lw=.7,ls=':');a.set_title(t);a.set_xlabel('Participants');a.set_ylim(.45,1.05)
ax[0].set_ylabel('AUC with random labels');ax[0].legend(frameon=False,fontsize=8.5,loc='lower left');plt.tight_layout();plt.savefig('fig1.png',dpi=200);plt.close()
Q=json.load(open(H+'yale/harm_audit.json'));S=[r for r in Q if r['data']=='sim'];R=[r for r in Q if r['data']=='abide'];N=[r for r in Q if r['data'] in('five','twelve')]
f,ax=plt.subplots(1,2,figsize=(8.6,4),sharey=True)
for a,p,o,t in((ax[0],'new_full','ob_full','Mean-difference classifier'),(ax[1],'new_ridge','ob_ridge','Ridge classifier')):
    for D,c,m,l in((S,G,'s','Simulated, independent'),(R,B,'o','ABIDE, 8 sites'),(N,O,'^','ABIDE, new layouts')):a.scatter([r[p] for r in D],[r[o] for r in D],c=c,marker=m,s=38,label=l)
    a.plot([.45,.95],[.45,.95],'k:',lw=.8);a.set_title(t);a.set_xlabel('Predicted AUC')
ax[0].set_ylabel('Observed AUC');ax[0].legend(frameon=False,fontsize=8.5);plt.tight_layout();plt.savefig('fig2.png',dpi=200);plt.close()
n1=np.r_[np.load(H+'yale/dx_null_0.npy'),np.load(H+'yale/dx_null_1.npy')];n2=np.load(H+'c3/studyC_scores.npz')['null']
f,ax=plt.subplots(1,2,figsize=(9,3.6),sharey=True)
for a,n,l,e,m,t in((ax[0],n1,.968,.547,.47,'Yale (67 patients, 147 controls)'),(ax[1],n2,.991,.444,.419,'Three cohorts (83 patients, 49 controls)')):
    a.hist(n,30,color='#cfcfcf',weights=np.ones(len(n))/len(n));a.axvline(m,c=B,lw=2,label='Main test, no leakage');a.axvline(e,c=B,lw=2,ls='--',label='Selection in training data');a.axvline(l,c=O,lw=2.5,label='Selection on everyone (leaky)');a.set_xlim(.2,1.02);a.set_ylim(0,.13);a.set_title(t,fontsize=10);a.set_xlabel('AUC')
ax[0].set_ylabel('Share of permutations');h,l=ax[0].get_legend_handles_labels();plt.gcf().legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=9);plt.tight_layout(rect=(0,.07,1,1));plt.savefig('fig3.png',dpi=200)
