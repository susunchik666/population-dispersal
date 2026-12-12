import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kantorovich_branching import Kantorovich, LY
from task3 import branches
from scipy.optimize import root
from solver2d.iterative_kantorovich import solve_iterative_kantorovich

EPS=.0005

def g_asym(x,y):
    return np.cos(np.pi*y/LY)+0*x

def g_sym(x,y):
    return np.cos(2*np.pi*y/LY)+0*x

def fold_system(u,K):
    b=K.shoot(u[:-1],u[-1])
    return np.r_[b['R'],np.linalg.det(b['Ra'])]

def check_iterative(K,u):
    # One fixed-point test on the corrected branch, including the full source.
    x=np.linspace(0,np.pi,301)
    X=K.shoot(u[:-1],u[-1],True)['sol'].sol(x)[:K.d]
    it=solve_iterative_kantorovich(u[-1],K.M,initial_profiles=X,nx_mesh=len(x),
        source=lambda x,y:u[-1]+K.eps*K.shape(x,y),rtol=1e-11,atol=1e-13,newton_tolerance=2e-8)
    err=np.max(abs(X-it.coefficient_values))
    assert err<1e-6
    return err

def main():
    D=np.load('results/branches.npz')
    control=Kantorovich(2,source_shape=g_sym,eps=EPS)
    C=branches(control,D['strip'][0,:-1])
    print('Control',C['bp'],check_iterative(control,C['north'][-1]),flush=True)
    np.savez('results/control.npz',**C)
    for sign,label,opp in [(1,'plus','south'),(-1,'minus','north')]:
        K=Kantorovich(2,source_shape=g_asym,eps=sign*EPS)
        curves={}
        for key,seed,orient,stop in [('connected',D['strip'][0],-1,.093),
                                     ('detached',D[opp][-1],1,.0925)]:
            u=np.r_[K.newton(seed[:-1],seed[-1]),seed[-1]]
            t=K.tangent(u)
            U,T=K.pseudo_arclength(u,t*np.sign(t[-1])*orient,.002,stop,hmax=.005)
            assert U[-1,-1]<=stop
            curves[key]=U
            flip=np.where(np.diff(np.sign(T[:,-1]))!=0)[0]
            if key=='connected':
                assert not len(flip)
                continue
            i,=flip
            sol=root(fold_system,U[i],args=(K,),tol=1e-11)
            v=sol.x
            assert np.max(abs(sol.fun))<1e-8 and v[-1]>=U[:,-1].max()-1e-10
            curves['fold']=v
            curves['bracket']=T[i:i+2,-1]
            print(label,v,sol.fun,T[i:i+2,-1],check_iterative(K,v),flush=True)
            for m in [3,4]:
                H=Kantorovich(m,source_shape=g_asym,eps=sign*EPS)
                def extended(w):
                    b=H.shoot(w[:m+1],w[m+1])
                    return np.r_[b['R'],b['Ra']@w[m+2:],w[m+3]-1]
                a=np.r_[v[:-1],0.]
                vec=np.linalg.svd(H.shoot(a,v[-1])['Ra'])[2][-1]
                rr=root(extended,np.r_[a,v[-1],vec/vec[1]],tol=1e-11)
                assert np.max(abs(rr.fun))<1e-7
                v=rr.x[:m+2]
                curves['fold'+str(m)]=v
                print(m,v,flush=True)
        np.savez('results/'+label+'.npz',**curves)
if __name__=='__main__':
    main()
