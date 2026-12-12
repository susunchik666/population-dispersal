"""Task 3 (role 3): branching and maps on the rectangle  [0, π] × [0, π/√0.94].

Uses the Kantorovich reduction of teammate #2 (solver2d/): y-dependence in the
orthonormal cosine basis φ_k(y), k = 0..M, so that n(x, y) = Σ X_k(x) φ_k(y) and

    X_k'' = q_k² X_k - <f(n), φ_k> - <s, φ_k>,   X_k'(0) = X_k'(π) = 0.

Shooting unknowns a = X(0) ∈ R^{M+1}; residual R(a, s̄) = X'(π).  This module adds
what continuation and branch searches need: the exact derivatives R_a (d×d) and
R_s (d) from the variational equations, and on top of them
  * parameter continuation on the north–south symmetric subspace (odd modes = 0),
  * a test function for the secondary bifurcation (odd block of R_a),
  * a branch-point locator (regular extended system),
  * the small-sphere search in R^{M+2} = (a, s̄),
  * pseudo-arclength continuation of the new branches.
"""
import numpy as np
from scipy.integrate import solve_ivp

from solver2d.kantorovich_2d_solver import cosine_basis, growth, growth_prime, LX, LY

RTOL, ATOL = 1e-11, 1e-13


class Kantorovich:
    def __init__(self, M=1, nyq=160, source_shape=None, eps=0.0):
        """source s(x, y) = s̄ + eps * source_shape(x, y)  (shape of zero mean)."""
        self.M, self.d = M, M + 1
        z, w = np.polynomial.legendre.leggauss(nyq)
        self.yq = 0.5 * LY * (z + 1.0)
        self.wq = 0.5 * LY * w
        self.Phi = cosine_basis(M, self.yq)          # (d, nyq)
        self.q2 = (np.arange(self.d) * np.pi / LY) ** 2
        self.e0 = np.zeros(self.d); self.e0[0] = np.sqrt(LY)   # <1, φ_k>
        self.shape, self.eps = source_shape, eps
        self.odd = np.arange(self.d) % 2 == 1
        self.even = ~self.odd

    # ---------------------------------------------------------------- shooting
    def _S(self, x, sbar):
        S = sbar * self.e0
        if self.eps and self.shape is not None:
            S = S + self.eps * (self.Phi @ (self.wq * self.shape(x, self.yq)))
        return S

    def _rhs(self, x, y, sbar):
        d = self.d
        X, V = y[:d], y[d:2 * d]
        P = y[2 * d:2 * d + d * d].reshape(d, d)
        Q = y[2 * d + d * d:2 * d + 2 * d * d].reshape(d, d)
        W, Z = y[2 * d + 2 * d * d:3 * d + 2 * d * d], y[3 * d + 2 * d * d:]
        n = X @ self.Phi
        F = self.Phi @ (self.wq * growth(n))
        JF = (self.Phi * (self.wq * growth_prime(n))) @ self.Phi.T
        H = np.diag(self.q2) - JF
        return np.concatenate([V, self.q2 * X - F - self._S(x, sbar),
                               Q.ravel(), (H @ P).ravel(),
                               Z, H @ W - self.e0])

    def shoot(self, a, sbar, dense=False):
        d = self.d
        y0 = np.concatenate([a, np.zeros(d), np.eye(d).ravel(), np.zeros(d * d),
                             np.zeros(d), np.zeros(d)])
        sol = solve_ivp(self._rhs, (0.0, LX), y0, args=(sbar,), method="DOP853",
                        rtol=RTOL, atol=ATOL, dense_output=dense)
        if not sol.success:
            raise RuntimeError(sol.message)
        yT = sol.y[:, -1]
        out = dict(R=yT[d:2 * d],
                   Ra=yT[2 * d + d * d:2 * d + 2 * d * d].reshape(d, d),
                   Rs=yT[3 * d + 2 * d * d:])
        if dense:
            out["sol"] = sol
        return out

    # ------------------------------------------------------- symmetric subspace
    def newton_sym(self, a0, sbar, tol=1e-12, maxit=30):
        """Newton on the even block with odd coefficients fixed at zero
        (they stay zero exactly: the y -> Ly - y symmetric subspace is invariant)."""
        a = np.where(self.even, a0, 0.0).astype(float)
        e = self.even
        for _ in range(maxit):
            r = self.shoot(a, sbar)
            da = np.linalg.solve(r["Ra"][np.ix_(e, e)], -r["R"][e])
            a[e] += da
            if np.max(abs(da)) < tol:
                return a
        raise RuntimeError("symmetric Newton failed")

    def newton(self, a0, sbar, tol=1e-12, maxit=40):
        """Newton with backtracking on |R| (full system)."""
        a = np.array(a0, float)
        r = self.shoot(a, sbar)
        for _ in range(maxit):
            da = np.linalg.lstsq(r["Ra"], -r["R"], rcond=None)[0]
            lam = 1.0
            while lam > 1e-4:
                rt = self.shoot(a + lam * da, sbar)
                if np.all(np.isfinite(rt["R"])) and \
                        np.linalg.norm(rt["R"]) < max(np.linalg.norm(r["R"]), 1e-14) * (1 - 1e-4 * lam) + 1e-15:
                    break
                lam *= 0.5
            else:
                if np.max(abs(r["R"])) < 1e-9 and np.max(abs(da)) < tol:
                    return a
                raise RuntimeError("No acceptable Newton step")
            a, r = a + lam * da, rt
            if np.max(abs(lam * da)) < tol:
                return a
        raise RuntimeError(f"Newton failed, |R| = {np.linalg.norm(r['R']):.2e}")

    def odd_test(self, a, sbar):
        """det of the odd block of R_a: zero where a north–south mode is neutral."""
        r = self.shoot(a, sbar)
        o = self.odd
        return np.linalg.det(r["Ra"][np.ix_(o, o)]) if o.any() else 1.0

    # ------------------------------------------------------- branch point
    def locate_branch_point(self, a, sbar, tol=1e-12, maxit=30):
        """Regular extended system for a symmetry-breaking branch point.

        Unknowns (a_even, s̄, v_odd):  R_even(a, s̄) = 0,  R_a^{odd,odd} v = 0,
        c·v = 1.  On the symmetric subspace this is the standard
        (Moore–Spence) system restricted to the odd block, which is regular at
        a simple pitchfork.  Jacobian by forward differences.
        """
        e, o = self.even, self.odd
        ne, no = e.sum(), o.sum()
        r = self.shoot(a, sbar)
        w, V = np.linalg.eig(r["Ra"][np.ix_(o, o)])
        v = np.real(V[:, np.argmin(abs(w))]); v /= v[0]
        c = np.zeros(no); c[0] = 1.0
        z = np.concatenate([a[e], [sbar], v])

        def G(z):
            aa = np.zeros(self.d); aa[e] = z[:ne]
            s, vv = z[ne], z[ne + 1:]
            rr = self.shoot(aa, s)
            return np.concatenate([rr["R"][e], rr["Ra"][np.ix_(o, o)] @ vv, [c @ vv - 1.0]])

        for _ in range(maxit):
            g = G(z)
            J = np.empty((len(z), len(z)))
            for i in range(len(z)):
                h = 1e-7 * max(1.0, abs(z[i]))
                zz = z.copy(); zz[i] += h
                J[:, i] = (G(zz) - g) / h
            dz = np.linalg.solve(J, -g)
            z += dz
            if np.max(abs(dz)) < tol:
                break
        aa = np.zeros(self.d); aa[e] = z[:ne]
        v = np.zeros(self.d); v[o] = z[ne + 1:]
        return aa, z[ne], v

    # ------------------------------------------------------- small sphere
    def sphere_search(self, u_star, radius, scale, n_starts=200, seed=0):
        """Zeros of R on the ellipsoid |D^{-1}(u - u*)| = radius in R^{d+1}.

        Newton on  (R(u) = 0,  |D^{-1}(u - u*)|² - radius² = 0)  from many
        starting directions; distinct converged points are returned.
        """
        rng = np.random.default_rng(seed)
        D = np.asarray(scale, float)
        d = self.d
        dirs = [np.eye(d + 1)[i] * sg for i in range(d + 1) for sg in (1, -1)]
        dirs += list(rng.normal(size=(n_starts, d + 1)))
        found = []
        for w in dirs:
            u = u_star + radius * D * w / np.linalg.norm(w)
            ok = False
            for _ in range(30):
                if np.linalg.norm((u-u_star)/D)>3*radius:
                    break
                r = self.shoot(u[:d], u[d])
                z = (u - u_star) / D
                g = np.concatenate([r["R"], [z @ z - radius**2]])
                J = np.vstack([np.hstack([r["Ra"], r["Rs"][:, None]]), 2 * z / D])
                try:
                    du = np.linalg.solve(J, -g)
                except np.linalg.LinAlgError:
                    break
                u = u + du
                if np.max(abs(du)) < 1e-12:
                    ok = True
                    break
            if ok and not any(np.linalg.norm((u - p) / D) < 1e-3 * radius for p in found):
                found.append(u.copy())
        return found

    # ------------------------------------------------------- pseudo-arclength
    def tangent(self, u, t_prev=None):
        r = self.shoot(u[:self.d], u[self.d])
        A = np.hstack([r["Ra"], r["Rs"][:, None]])
        t = np.linalg.svd(A)[2][-1]
        if t_prev is not None and t @ t_prev < 0:
            t = -t
        return t

    def pseudo_arclength(self, u0, t0, h, s_stop, nmax=400, hmax=0.01, hmin=1e-6):
        d = self.d
        U, T = [np.array(u0, float)], [np.array(t0, float)]
        u, t = U[0], T[0]
        while len(U) < nmax:
            v = u + h * t
            ok = False
            for _ in range(20):
                r = self.shoot(v[:d], v[d])
                g = np.concatenate([r["R"], [t @ (v - u) - h]])
                J = np.vstack([np.hstack([r["Ra"], r["Rs"][:, None]]), t])
                dv = np.linalg.solve(J, -g)
                v += dv
                if np.max(abs(dv)) < 1e-12:
                    ok = True
                    break
            if not ok:
                h *= 0.5
                if h < hmin:
                    break
                continue
            t = self.tangent(v, t)
            u = v
            U.append(u.copy()); T.append(t.copy())
            h = min(h * 1.3, hmax)
            if (u[d] - s_stop) * (U[0][d] - s_stop) <= 0:
                break
        return np.array(U), np.array(T)

    # ------------------------------------------------------- maps & checks
    def density(self, a, sbar, x, y):
        sol = self.shoot(a, sbar, dense=True)["sol"]
        X = sol.sol(x)[:self.d]
        return X.T @ cosine_basis(self.M, y)          # (len(x), len(y))

    def independent_residual(self, a, sbar, nx=801, ny=201):
        """max |n_xx + n_yy + f(n) + s| on a tensor grid: n_xx by 4th-order FD of the
        reconstructed map (not by the projected ODE), n_yy exactly from the basis.
        Includes the Kantorovich truncation error."""
        x = np.linspace(0, LX, nx); y = np.linspace(0, LY, ny)
        sol = self.shoot(a, sbar, dense=True)["sol"]
        X = sol.sol(x)[:self.d]
        Phi = cosine_basis(self.M, y)
        n = X.T @ Phi
        nyy = (-(self.q2[:, None]) * X).T @ Phi
        h = x[1] - x[0]
        nxx = np.full_like(n, np.nan)
        nxx[2:-2] = (-n[4:] + 16 * n[3:-1] - 30 * n[2:-2] + 16 * n[1:-3] - n[:-4]) / (12 * h * h)
        s = sbar + (self.eps * self.shape(x[:, None], y[None, :]) if self.eps else 0.0)
        res = nxx + nyy + growth(n) + s
        flux_x = np.max(np.abs(sol.sol([0.0, LX])[self.d:2 * self.d].T @ Phi))
        return float(np.nanmax(np.abs(res))), float(flux_x)


def contour_x(n, x, level=1.0):
    """x-position where n(·, y) crosses `level` (first crossing from the west), per y column."""
    xc = np.full(n.shape[1], np.nan)
    for j in range(n.shape[1]):
        c = n[:, j] - level
        k = np.where(np.diff(np.sign(c)) != 0)[0]
        if len(k):
            i = k[0]
            xc[j] = x[i] - c[i] * (x[i + 1] - x[i]) / (c[i + 1] - c[i])
    return xc
