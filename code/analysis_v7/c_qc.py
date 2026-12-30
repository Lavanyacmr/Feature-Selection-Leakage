import json,glob,os,numpy as np,pandas as pd
rows=[]
for d in('ds002748','ds005917','ds006731'):
    P=pd.read_csv(f'x_on/{d}/participants.tsv',sep='\t').set_index('participant_id')
    for f in sorted(glob.glob(f'c3/{d}/sub-*/report.json')):
        s=f.split('/')[2];r=json.load(open(f));fd=np.loadtxt(os.path.dirname(f)+'/fd_power.txt');Z=np.load(f'c3/{d}/{s}/{s}_FCz_dosenbach160.npy');g=str(P.group[s])
        dx=1 if (d=='ds002748' and str(P.get('ICD-10',pd.Series(dtype=str)).get(s,''))=='F32') or (d!='ds002748' and g in('MDD','DEP','TRD','MDS')) else 0 if g.lower() in('control','hc','hv') else -1
        rows.append(dict(cohort=d,sub=s,group=g,dx=dx,age=pd.to_numeric(P.age[s],errors='coerce'),fd=fd.mean(),fd05=(fd>.5).mean(),vols=r['n_timepoints'],tr=r['TR'],rois=160-r['rois_with_zero_signal'],dice=r.get('bold_t1_overlap_dice'),t1ml=r.get('t1_brain_ml'),cov=r['brain_coverage_fraction'],re=r.get('raw_recleaning_max_abs_r_difference'),notes=';'.join(r.get('notes',[])),nan=int(np.isnan(Z).sum())))
q=pd.DataFrame(rows);q['excl_fd']=q.fd>.2;q['excl_fd05']=q.fd05>.2;q['excl_roi']=q.rois<150;q.to_csv('c3/qc.csv',index=False)
print(q.groupby(['cohort','group','dx']).size());print(q.groupby('cohort')[['dice','t1ml','cov','re','rois','vols','tr','fd','nan']].agg(['min','median','max']).T.to_string())
print(q[(q.dice<.87)|(q.t1ml<1100)|(q.t1ml>1900)|(q.rois<160)][['cohort','sub','dice','t1ml','rois','cov']].to_string())
print(q[q.dx>=0].groupby(['cohort','dx'])[['excl_fd','excl_fd05','excl_roi']].sum());print(q[~(q.excl_fd|q.excl_fd05|q.excl_roi)&(q.dx>=0)].groupby(['cohort','dx']).agg(n=('sub','size'),age=('age','mean'),fd=('fd','mean')));print(q.age.isna().sum(),q.notes[q.notes!=''].tolist())
