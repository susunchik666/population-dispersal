"""Cross-check the coupled continuation using scalar shooting on all diagram nodes."""
import numpy as np
from task4 import Solver
from kantorovich_branching import Kantorovich,cosine_basis,LX,LY
from task5 import g_asym,g_sym

class Cosine:
    def __init__(self,mode):
        self.mode=mode

    def project(self,m,x):
        z=np.zeros((m+1,len(x)))
        z[self.mode]=np.sqrt(LY/2)
        return z

def spectrum(K,u):
    x=np.linspace(0,LX,1201)
    n=K.shoot(u[:-1],u[-1],True)['sol'].sol(x)[0]/np.sqrt(LY)
    b=cosine_basis(32,x,LX)
    w=np.full_like(x,x[1])
    w[[0,-1]]*=.5
    h=(b*(w*(1.16*(1-3*(n-1)**2)-.94)))@b.T-np.diag(np.arange(33)**2)
    return np.linalg.eigvalsh(h)[-1]

def main():
    checks=[]
    for name,mode,e in [('branches',1,0.),('control',2,.0005),('plus',1,.0005),('minus',1,-.0005)]:
        d=np.load('results/'+name+'.npz')
        k=Kantorovich(2,source_shape=g_asym if mode==1 else g_sym,eps=e)
        solver=Solver(2,300,Cosine(mode))
        if name=='branches':
            eig=[spectrum(k,u) for u in [d['strip'][0],d['bp'],d['strip'][-1]]]
            print('Odd eigenvalues at start, junction and endpoint:',eig)
            assert eig[0]>0>eig[2] and abs(eig[1])<1e-8
            np.savetxt('results/spectrum.csv',eig)
        keys=['strip','north','south'] if name in ['branches','control'] else ['connected','detached']
        for key in keys:
            for i,u in enumerate(d[key]):
                result=k.shoot(u[:-1],u[-1],True)
                Z=result['sol'].sol(solver.x)[:6].reshape(2,3,-1)
                Y,hist=solver.solve(Z,u[-1],e)
                delta=np.max(abs(Z-Y))
                assert delta<1e-6 and np.max(abs(result['R']))<1e-8
                checks.append([name,key,i,u[-1],len(hist),delta])
            print(name,key,len(d[key]),max(row[-1] for row in checks),flush=True)
    np.savetxt('results/sweeps.csv',checks,fmt='%s',delimiter=',',
                header='diagram,curve,index,mean,sweeps,max_state_change',comments='')

if __name__=='__main__':
    main()
