"""Exploratory: leaky vs leak-free CPM on the real targets and on shuffled (pure-noise) targets."""
import sys, json, time, numpy as np
sys.path.insert(0, '/path/to/project/analysis')
import core, cpm
D = core.load_data('/path/to/project/qc_in/r', '/path/to/project/realdata/bids/participants.tsv', '/path/to/project/qc_in/qc_rows.json')
out = {}
for t in core.PRIMARY:
    y = D['Y'][t]; idx = ~np.isnan(y)
    X, g, C, yy = D['X'][idx], D['group'][idx], D['cov'][idx], y[idx]
    reps = core.make_folds(g, 100, seed0=1000)
    t0 = time.time()
    m_free = core.metrics(*cpm.cpm_cv(X, yy, C, reps))['r']
    m_leak = core.metrics(*cpm.cpm_cv(X, yy, C, reps, leaky=True))['r']
    rng = np.random.default_rng(99); sh_free, sh_leak = [], []
    for k in range(100):
        p = rng.permutation(len(yy))
        sh_free.append(core.metrics(*cpm.cpm_cv(X, yy[p], C[p], reps, n_rep=5))['r'])
        sh_leak.append(core.metrics(*cpm.cpm_cv(X, yy[p], C[p], reps, leaky=True, n_rep=5))['r'])
    out[t] = dict(real_free=m_free, real_leaky=m_leak, shuffled_free_mean=float(np.mean(sh_free)), shuffled_leaky_mean=float(np.mean(sh_leak)),
                  shuffled_leaky_p5_p95=[float(np.percentile(sh_leak, 5)), float(np.percentile(sh_leak, 95))])
    print(f"{t:15s} real: leak-free r={m_free:+.3f}  leaky r={m_leak:+.3f} | shuffled (noise): leak-free mean {np.mean(sh_free):+.3f}  leaky mean {np.mean(sh_leak):+.3f} [5-95%: {np.percentile(sh_leak,5):+.2f}, {np.percentile(sh_leak,95):+.2f}]  ({time.time()-t0:.0f}s)", flush=True)
json.dump(out, open('/path/to/project/analysis/leaky_demo.json', 'w'), indent=1)
