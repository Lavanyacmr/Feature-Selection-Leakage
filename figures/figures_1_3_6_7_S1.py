import json,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'});B,O,G='#1f5fa8','#d1711a','#7a7a7a';J=lambda f:json.load(open(f))
# A pipeline
f,ax=plt.subplots(figsize=(9.2,3.9));ax.set_xlim(-1,100);ax.set_ylim(0,44);ax.axis('off')
def row(y,c,title,steps):
    ax.text(0,y+13.5,title,color=c,weight='bold',fontsize=11)
    for i,(t,fill) in enumerate(steps):
        x=i*20.4;ax.add_patch(FancyBboxPatch((x,y),17,10.5,boxstyle='round,pad=0.2,rounding_size=1',fc=fill,ec=c,lw=1.4));ax.text(x+8.5,y+5.25,t,ha='center',va='center',fontsize=8.6)
        if i<len(steps)-1:ax.annotate('',(x+20,y+5.25),(x+17.4,y+5.25),arrowprops=dict(arrowstyle='->',color=c,lw=1.5))
W,Lb,Lo='white','#e4edf7','#fbe6d3'
row(25,B,'Correct: test people are set aside first',[('All\nparticipants',W),('Split into\ntraining and test',Lb),('Harmonise and\nselect features:\ntraining only',Lb),('Train the\nmodel',W),('Test: AUC\nabout 0.50 when\nno signal exists',Lb)])
row(3,O,'Leaky: test people influence the features',[('All\nparticipants',W),('Harmonise and\nselect features:\nEVERYONE',Lo),('Split into\ntraining and test',W),('Train the\nmodel',W),('Test: AUC can\nbe near 1.00 with\nno signal',Lo)])
plt.tight_layout();plt.savefig('figA_pipeline.png',dpi=200);plt.close()
# B leakage ablation
a,b=J('d1_abide0.json'),J('d1_abide1.json');real=J('d1_real.json');K=list(real);lab=['None (correct)','Scaling','Tuning','Harmonisation','Feature selection','Harmonisation\n+ selection','All four']
f,ax=plt.subplots(1,2,figsize=(10,4.3),sharey=True,gridspec_kw=dict(width_ratios=[1.7,1]));yy=np.arange(7)[::-1]
for j,(k,c,l) in enumerate((('equal','#a9c4e2','equal in all sites'),('moderate','#5b8fc7','20% to 60%'),('strong',B,'15% to 85%'))):
    M=np.array([[r[m] for m in K] for r in a[k]+b[k]]);ax[0].barh(yy+(1-j)*.26,M.mean(0)-.5,.25,left=.5,color=c,xerr=1.96*M.std(0)/len(M)**.5,error_kw=dict(lw=1,ecolor='#333'),label=l)
ax[0].set_yticks(yy,lab);ax[0].legend(title='Share of patients per site',frameon=False,fontsize=8.5,title_fontsize=8.5,loc='upper right');ax[0].set_title('Random labels (ABIDE, 320 people)',fontsize=10.5)
v=np.array([real[m] for m in K]);ax[1].barh(yy,v-.5,.5,left=.5,color=[B if x<.6 else O for x in v]);ax[1].set_title('Real diagnosis (three depression cohorts)',fontsize=10.5)
for y,x in zip(yy,v):ax[1].text(x+(.012 if x>=.5 else -.012),y,f'{x:.2f}',va='center',ha='left' if x>=.5 else 'right',fontsize=8.5)
for q,lim in zip(ax,((.45,1.0),(.15,1.12))):q.axvline(.5,c='k',lw=.8);q.set_xlim(*lim);q.set_xlabel('AUC (0.50 = chance)')
plt.tight_layout();plt.savefig('figB_leakage_ablation.png',dpi=200);plt.close()
# C formula baselines
f,ax=plt.subplots(1,3,figsize=(10,3.7),sharey=True,sharex=True);Y,A=J('d2_yale.json')['rows'],J('d2_abide.json')['rows']
for q,(k,t) in zip(ax,(('independent','Independent features'),('average','Average correlation'),('full','Full formula'))):
    for D,c,m,l in((Y,B,'o','Yale'),(A,O,'^','ABIDE')):q.scatter([r[k] for r in D],[r['observed'] for r in D],c=c,marker=m,s=26,alpha=.8,label=l)
    e=np.array([abs(r[k]-r['observed']) for r in Y+A]);q.plot([.55,1],[.55,1],'k:',lw=.9);q.set_title(f'{t}\nmean error {e.mean():.3f}',fontsize=10.5);q.set_xlabel('Predicted AUC')
ax[0].set_ylabel('Observed AUC, random labels');ax[0].legend(frameon=False,fontsize=9);plt.tight_layout();plt.savefig('figC_formula_baselines.png',dpi=200);plt.close()
# D models
MM=['Logistic regression','Linear SVM','Ridge','Random forest','Neural network'];f,ax=plt.subplots(1,4,figsize=(11,3.9),sharey=True,sharex=True);yy=np.arange(5)[::-1]
for q,(fn,t) in zip(ax,(('rand_yale','Yale, random labels'),('rand_abide','ABIDE, random labels'),('real_yale','Yale, real diagnosis'),('coh','Three cohorts,\nreal diagnosis'))):
    D=J(f'd4_{fn}.json')
    for md,c,l in(('correct',B,'Correct'),('leaky',O,'Leaky selection')):
        P=[]
        for m in MM:
            v=D[f'{m} | {md}'];P.append((np.mean(v),np.mean(v)-1.96*np.std(v)/len(v)**.5,np.mean(v)+1.96*np.std(v)/len(v)**.5) if isinstance(v,list) else (v['auc_averaged_scores'],v['lo'],v['hi']))
        P=np.array(P);q.hlines(yy,P[:,1],P[:,2],color=c,lw=2);q.plot(P[:,0],yy,'o',c=c,ms=6,label=l)
    q.axvline(.5,c='k',lw=.8,ls=':');q.set_title(t,fontsize=10);q.set_xlim(.3,1.03);q.set_xlabel('AUC')
ax[0].set_yticks(yy,MM);h,l=ax[0].get_legend_handles_labels();f.legend(h,l,loc='lower center',ncol=2,frameon=False);plt.tight_layout(rect=(0,.06,1,1));plt.savefig('figD_models.png',dpi=200);plt.close()
# E heat map
H=J('d5.json');M=np.array(H['M']);f,ax=plt.subplots(1,2,figsize=(10.4,3.7),sharey=True,layout='constrained')
for q,m,t in((ax[0],M[0],'Connectivity as correlated as in ABIDE'),(ax[1],M[1],'Independent features')):
    im=q.imshow(m,cmap='Blues',vmin=.5,vmax=1,aspect='auto');q.set_title(t,fontsize=10.5);q.set_xticks(range(len(H['n'])),H['n']);q.set_yticks(range(len(H['alpha'])),H['alpha']);q.set_xlabel('Total participants (half patients)');q.spines[:].set_visible(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):q.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',fontsize=7.6,color='white' if m[i,j]>.8 else '#222')
ax[0].set_ylabel('Selection threshold (p)');f.colorbar(im,ax=ax,label='Expected false AUC',shrink=.9);plt.savefig('figE_heatmap.png',dpi=200)
