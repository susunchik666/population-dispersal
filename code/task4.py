"""Team's shifted iterative solver, restricted to the two assignment routes."""
from pathlib import Path
import subprocess
import numpy as np
from kantorovich_branching import Kantorovich, LX, LY, cosine_basis
root=Path(__file__).resolve().parent
subprocess.run(['g++','-O3','-shared','-fPIC','shoot.cpp','-o','shoot.so'],check=True,cwd=root)

class Flat:
    def project(self,m,x):
        P=np.zeros((m+1,len(x)))
        P[1]=np.sqrt(LY/2)
        return P

def path(sign, r=1, amp=0.005):
    e = sign * amp
    return np.array(
        [(0.158, a) for a in np.linspace(0, e, 10 * r + 1)]
        + [(s, e) for s in np.linspace(0.158, 0.093, 65 * r + 1)[1:]]
        + [(0.093, a) for a in np.linspace(e, 0, 10 * r + 1)[1:]]
    )


import ctypes as ct

ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
shoot = ct.CDLL(str(root / "shoot.so")).shoot
shoot.argtypes = [ct.c_int, ct.c_double, ptr, ct.c_double, ptr, ptr, ptr]


class Solver:
    def __init__(self, m, N, source, sigma=0.15, memory=7):
        self.sigma = sigma
        self.memory = memory
        self.derivative = np.zeros(m + 1)
        self.x = np.linspace(0, LX, N + 1)
        self.h = LX / N
        self.N = N
        self.m = m
        self.y = (np.arange(24) + 0.5) * LY / 24
        self.B = cosine_basis(m, self.y)
        self.Q = np.arange(m + 1) ** 2 * 0.94
        self.shift = source.project(m, np.linspace(0, LX, 2 * N + 1))

    def sweep(self, Z, s, e, shift=0.15):
        X, V = Z.copy()
        h = self.h
        U = np.empty((self.m + 1, 2 * self.N + 1))
        U[:, ::2] = X
        U[:, 1::2] = (X[:, :-1] + X[:, 1:]) / 2 + h / 8 * (V[:, :-1] - V[:, 1:])
        c = np.empty((U.shape[1], 4))
        calls = []
        for k, b in enumerate(self.B):
            old = U[k].copy()
            U[k] = 0
            t = U.T @ self.B - 1  # f=1.16*(t-t^3)
            w = 1.16 * LY / len(b)
            c[:, 0] = (
                w * ((t * t * t - t) @ b)
                - e * self.shift[k]
                - (s * np.sqrt(LY) if k == 0 else 0)
            )
            c[:, 1] = self.Q[k] + w * ((3 * t * t - 1) @ (b * b))
            c[:, 2] = 3 * w * (t @ (b**3))
            c[:, 3] = w * np.sum(b**4)
            # Shift the scalar Jacobian away from a zero eigenvalue. Vanishes at convergence.
            if k == 1:
                c[:, 1] += shift
                c[:, 0] -= shift * old
            j = shoot(self.N, h, c, X[k, 0], X[k], V[k], self.derivative[k : k + 1])
            if j < 0:
                raise ValueError((k, j, float(self.derivative[k])))
            calls.append(j)
            U[k, ::2] = X[k]
            U[k, 1::2] = (X[k, :-1] + X[k, 1:]) / 2 + h / 8 * (V[k, :-1] - V[k, 1:])
        return np.array([X, V]), calls

    def solve(self, Z, s, e):
        G = []
        F = []
        history = []
        for i in range(60):
            Y, calls = self.sweep(Z, s, e, self.sigma)
            f = (Y - Z).ravel()
            err = np.max(abs(f))
            history.append([err, *calls])
            if err < 3e-11 and i >= 1:
                return Y, history
            if err > 0.2:
                raise ValueError(err)
            G = (G + [Y.ravel()])[-self.memory :]
            F = (F + [f])[-self.memory :]
            if i == 0 or self.memory == 0:
                Z = Y
                continue
            # Anderson acceleration of complete Gauss-Seidel sweeps
            a = np.linalg.lstsq(np.diff(F, axis=0).T, f, rcond=1e-10)[0]
            Z = (G[-1] - a @ np.diff(G, axis=0)).reshape(Y.shape)
        raise ValueError(("limit", err))

def main():
    maps=np.load('results/maps.npz')
    a=np.pad(np.load('results/branches.npz')['strip'][0,:-1],(0,2))
    K=Kantorovich(4)
    x,y=maps['x'],maps['y']
    initial=K.shoot(a,.158,True)['sol'].sol(x).reshape(-1,len(x))[:10].reshape(2,5,-1)
    for sign,name in [(1,'north'),(-1,'south')]:
        for r in (1,2):
            solver=Solver(4,300,Flat())
            Z=initial.copy()
            history=[]
            for s,e in path(sign,r):
                Z,info=solver.solve(Z,s,e)
                assert s>=abs(e) and (Z[0].T@solver.B).min()>0
                history.append([s,e,Z[0,1,0],len(info),info[-1][0],abs(Z[1,:,-1]).max()])
            n=Z[0].T@cosine_basis(4,y)
            delta=np.max(abs(n-maps[name+'4']))
            print(name,r,delta,history[-1],flush=True)
            assert delta<1e-6
            np.savetxt(f'results/{name}{r}.csv',history,delimiter=',',
                header='mean,epsilon,X1,sweeps,change,flux',comments='')
            np.save(f'results/{name}{r}.npy',n)
if __name__=='__main__':
    main()
