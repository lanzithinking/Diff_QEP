"Plot comparison of various models"

import os
import numpy as np

os.makedirs('./results', exist_ok=True)

qs=[0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
algs=['q='+str(i) for i in qs]
num_algs=len(algs)

# set the format
n_obs = 200
folder = './summary/obs'+str(n_obs)
header = ('Method', 'ERR1', 'ERR2', 'ERRinf', 'RLE1', 'REL2', 'RLEinf', 'time')
incl_header = True
fmt = ('%s',)+('%.4f',)*7
# obtain results
formats = ('i4','S20')+('f4',)*7

for j in range(num_algs):
    f_read=np.loadtxt(os.path.join(folder,'inverse_elliptic_QEP_q'+str(round(qs[j],1))+'_NGD.txt'), delimiter=',', dtype={'names':('seed',)+header,'formats':formats})
    stats = []
    for r_i in f_read:
        if r_i[1].astype(str)==algs[j]: stats.append(list(r_i)[2:])
    stats = np.stack(stats)
    stats = stats[np.isfinite(stats).all(axis=1)]
    with open(os.path.join(folder, 'summary_mean.csv'),'ab') as f:
        np.savetxt(f, np.concatenate([[algs[j]],stats.mean(0)])[None,:], fmt='%s', delimiter=',', header=','.join(header) if incl_header else '')
    f.close()
    with open(os.path.join(folder, 'summary_std.csv'),'ab') as f:
        np.savetxt(f, np.concatenate([[algs[j]],stats.std(0,ddof=1)])[None,:], fmt='%s', delimiter=',', header=','.join(header) if incl_header else '')
    f.close()
    incl_header = False
