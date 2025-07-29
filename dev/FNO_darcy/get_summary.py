"Plot comparison of various models"

import os
import numpy as np


qs=[0.5, 1.0, 1.5, 2.0]
algs=['q='+str(i) for i in qs]
num_algs=len(algs)
pars=['inverse','pde']
num_pars=len(pars)

# set the format
n_obs = 2000
folder = './summary/obs'+str(n_obs)
os.makedirs(folder, exist_ok=True)
header = ('Method', 'MAE', 'MSE', 'ERRinf', 'RLE1', 'REL2', 'RLEinf', 'time')
# incl_header = True
fmt = ('%s',)+('%.4f',)*7
# obtain results
formats = ('i4','S20')+('f4',)*7


for i in range(num_pars):
    incl_header = True
    for j in range(num_algs):
        f_read=np.loadtxt(os.path.join(folder,pars[i]+'_darcy_QEP_q'+str(round(qs[j],1))+'_NGD.txt'), delimiter=',', dtype={'names':('seed',)+header,'formats':formats})
        stats = []
        for r_i in f_read:
            if r_i[1].astype(str)==algs[j]: stats.append(list(r_i)[2:])
        stats = np.stack(stats)
        stats = stats[np.isfinite(stats).all(axis=1)]
        with open(os.path.join(folder, pars[i]+'_summary_mean.csv'),'ab') as f:
            np.savetxt(f, np.concatenate([[algs[j]],stats.mean(0)])[None,:], fmt='%s', delimiter=',', header=','.join(header) if incl_header else '')
        f.close()
        with open(os.path.join(folder, pars[i]+'_summary_std.csv'),'ab') as f:
            np.savetxt(f, np.concatenate([[algs[j]],stats.std(0,ddof=1)])[None,:], fmt='%s', delimiter=',', header=','.join(header) if incl_header else '')
        f.close()
        incl_header = False
