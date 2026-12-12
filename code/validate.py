"""Cross-file validation and a separate collocation check for Task 2."""
import numpy as np
from scipy.integrate import solve_bvp
from task2 import residual
from pathlib import Path
import csv

def check():
    folder=Path('results')
    ref=np.genfromtxt('lab1a_1b_reference_profiles.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    summary=[]
    for route,name in [('plus','west'),('minus','east')]:
        data=np.load(folder/f'route_{route}.npz')
        x,n=data['x'],data['profiles'][-1]
        target=ref[(ref['s_bar']==.195)&(ref['branch']==name)]
        assert np.allclose(target['x'],x[::2])
        discrepancy=max(abs(target['n']-n[::2]))
        # No shooting data in the initial guess for the collocation solve.
        sign=1 if name=='west' else -1
        y=np.array([.82+sign*.22*np.cos(x),-sign*.22*np.sin(x)])
        sol=solve_bvp(lambda x,y: np.array([y[1],1.16*y[0]*(y[0]-1)*(y[0]-2)-.195]),
                      lambda a,b:np.r_[a[1],b[1]],x,y,tol=1e-10,max_nodes=10000)
        independent=max(abs(sol.sol(x)[0]-n))
        assert sol.success and max(discrepancy,independent)<1e-8
        summary.append([name,discrepancy,independent])
        print(summary[-1])
    with open(folder/'crosscheck.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['branch','strip_export_201','collocation_401'])
        w.writerows(summary)
    for row in csv.DictReader(open(folder/'folds.csv')):
        a,s,e=map(float,[row['a'],row['s_bar'],row['epsilon']])
        r,ra,rs=residual(a,s,e)
        h=1e-5
        raa=(residual(a+h,s,e)[1]-residual(a-h,s,e)[1])/(2*h)
        print('Fold derivatives',rs,raa)
        assert max(abs(r),abs(ra))<1e-9 and abs(rs*raa)>1e-5
    maps=np.load(folder/'maps.npz')
    for name in ['north','south']:
        n=np.load(folder/(name+'2.npy'))
        assert np.max(abs(n-maps[name+'4']))<1e-7
        assert np.max(abs(n-np.load(folder/(name+'1.npy'))))<1e-7
    for name in ['branches','control']:
        D=np.load(folder/(name+'.npz'))
        assert len(D['cuts'])==4
        print(name,D['bp'][-1],D['north'][-1])
    p,m=[np.load(folder/(key+'.npz')) for key in ['plus','minus']]
    assert np.allclose(p['fold4'],m['fold4']*[1,-1,1,-1,1,1],atol=1e-8)
    for d in [p,m]:
        assert np.prod(d['bracket'])<0 and abs(d['fold4'][-1]-d['fold'][-1])<1e-6
    print('All checks passed.')

if __name__=='__main__':
    check()
