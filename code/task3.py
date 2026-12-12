"""Reconstruct the secondary pitchfork from the strip export."""
import numpy as np
from kantorovich_branching import Kantorovich, contour_x, LX, LY
from solver2d.iterative_kantorovich import solve_iterative_kantorovich

def branches(K, start):
    rates = np.linspace(.158, .093, 66)
    a = start.copy()
    strip, test = [], []
    for s in rates:
        a = K.newton_sym(a,s)
        strip.append(np.r_[a,s])
        test.append(K.odd_test(a,s))
    i, = np.where(np.signbit(test[1:]) != np.signbit(test[:-1]))[0]
    ac, sc, _ = K.locate_branch_point(strip[i][:-1], rates[i])
    bp = np.r_[ac,sc]
    print("Critical point", bp, flush=True)
    cuts = np.array(K.sphere_search(bp,.01,[1]*K.d+[.1],n_starts=4))
    assert len(cuts)==4
    data = dict(strip=np.array(strip), test=test, bp=bp, cuts=cuts)
    for name,sign in [('north',-1),('south',1)]:
        u, = cuts[sign*cuts[:,1]>.001]
        t = K.tangent(u)
        U,T = K.pseudo_arclength(u,-np.sign(t[-1])*t,.003,.093)
        assert U[-1,-1]<=.093 and np.all(T[:,-1]<0)
        end = K.newton(U[-1,:-1],.093)
        data[name]=np.vstack([bp,U[:-1],np.r_[end,.093]])
    print('Branch point',bp,'cuts',cuts,flush=True)
    return data

def main():
    rows=np.genfromtxt('lab1a_1b_reference_profiles.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    west=rows[(rows['branch']=='west') & (rows['s_bar']==.158)]
    data=branches(Kantorovich(2),np.array([west['n'][0]*np.sqrt(LY),0.,0.]))
    np.savez('results/branches.npz',**data)
    x,y=np.linspace(0,LX,301),np.linspace(0,LY,201)
    maps=dict(x=x,y=y)
    for name in ['strip','north','south']:
        a=data[name][-1,:-1]
        for m in range(2,5):
            k=Kantorovich(m)
            a=k.newton(np.pad(a,(0,k.d-len(a))),.093)
            n=k.density(a,.093,x,y)
            err,flux=k.independent_residual(a,.093)
            xc=contour_x(n,x)
            print(name,m,xc[[0,-1]],err,flux,flush=True)
            assert np.all(np.sum(np.diff(np.sign(n-1),axis=0)!=0,axis=0)==1)
            maps[f'{name}{m}']=n
            maps[f'check_{name}{m}']=[xc[0],xc[-1],err,flux]
        profiles=k.shoot(a,.093,True)['sol'].sol(x)[:5]
        it=solve_iterative_kantorovich(.093,M=4,initial_profiles=profiles,nx_mesh=len(x),
                rtol=1e-11,atol=1e-13,newton_tolerance=2e-8)
        diff=np.max(abs(it.density(x,y)-n))
        print('Iterative check',it.outer_iterations,diff,flush=True)
        assert diff<1e-6
        maps['a_'+name]=a
        maps['iter_'+name]=diff
    assert np.max(abs(maps['north4']-maps['south4'][:,::-1]))<1e-7
    np.savez('results/maps.npz',**maps)

if __name__=='__main__':
    main()
