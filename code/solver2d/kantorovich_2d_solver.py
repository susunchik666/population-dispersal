"""
Two-dimensional Kantorovich--shooting solver for the stationary population model.

Equation:
    n_xx + n_yy + f(n) + s(x,y) = 0
    f(n) = -1.16*n*(n-1)*(n-2)

Neumann conditions on all four sides of
    [0, pi] x [0, pi/sqrt(0.94)].

The y-dependence is expanded in an orthonormal cosine basis. The
resulting coupled ODE boundary-value problem in x is solved by shooting.
Newton's Jacobian is obtained by integrating the variational equations.

Dependencies: numpy, scipy, matplotlib (matplotlib only for optional plots).
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp


LX = np.pi
LY = np.pi / np.sqrt(0.94)


def growth(n):
    return -1.16 * n * (n - 1.0) * (n - 2.0)


def growth_prime(n):
    return -1.16 * (3.0 * n**2 - 6.0 * n + 2.0)


@dataclass
class KantorovichResult:
    M: int
    sbar: float
    coefficients_at_west: np.ndarray
    x_mesh: np.ndarray
    coefficient_values: np.ndarray
    shooting_residual: float
    newton_iterations: int
    solver: object
    q: np.ndarray
    phi_y: np.ndarray
    y_quad: np.ndarray
    y_weights: np.ndarray
    source: object = None 


    def coefficients(self, x):
        """Return X_k(x) and X'_k(x), arrays with shape (M+1, len(x))."""
        values = self.solver.sol(np.asarray(x))
        d = self.M + 1
        X = values[:d]
        V = values[d:2*d]
        return X, V

    def density(self, x, y):
        """Evaluate n(x,y) on a tensor grid; x and y are 1-D arrays."""
        x = np.asarray(x)
        y = np.asarray(y)
        X, _ = self.coefficients(x)
        Phi = cosine_basis(self.M, y, LY)
        return X.T @ Phi

    def x_flux_residual(self):
        """Return max absolute x-derivative at the west/east boundaries."""
        _, V = self.coefficients(np.array([0.0, LX]))
        return float(np.max(np.abs(V)))


def cosine_basis(M, y, Ly=LY):
    y = np.asarray(y)
    q = np.arange(M + 1) * np.pi / Ly
    Phi = np.empty((M + 1, y.size))
    Phi[0, :] = 1.0 / np.sqrt(Ly)
    for k in range(1, M + 1):
        Phi[k, :] = np.sqrt(2.0 / Ly) * np.cos(q[k] * y)
    return Phi


def solve_kantorovich_shooting(sbar, M=1, initial_coefficients=None, source=None, ny_quad=160, rtol=2e-9, atol=2e-11, newton_tolerance=2e-9, max_newton_iter=20):
    """
    Solve the projected Kantorovich system.

    Parameters
    ----------
    sbar : float
        Mean uniform release rate.
    M : int
        Highest cosine mode. M=0 is the y-independent 1-D problem;
        M=1 is the minimum model able to represent north-south asymmetry.
    initial_coefficients : array, optional
        Initial values X_k(0). For the lifted west-high profile at sbar=.158, use [1.1394649806*sqrt(LY), 0, ..., 0].
    source : callable or None
        Optional full source s(x,y). If None, source is uniform sbar.
        If supplied, it must have mean sbar. Its projected coefficients are evaluated at each x by Gauss-Legendre quadrature.
    """
    if M < 0:
        raise ValueError("M must be nonnegative.")

    z, w = np.polynomial.legendre.leggauss(ny_quad)
    yq = 0.5 * LY * (z + 1.0)
    wq = 0.5 * LY * w
    Phi_q = cosine_basis(M, yq)
    q = np.arange(M + 1) * np.pi / LY
    d = M + 1

    if initial_coefficients is None:
        # A neutral default guess; continuation should pass the previous converged solution's western coefficients.
        initial_coefficients = np.zeros(d)
        initial_coefficients[0] = 0.8 * np.sqrt(LY)
    a = np.asarray(initial_coefficients, dtype=float).copy()
    if a.shape != (d,):
        raise ValueError(f"initial_coefficients must have shape ({d},)")

    def projected_source(x):
        if source is None:
            S = np.zeros(d)
            S[0] = sbar * np.sqrt(LY)
            return S
        values = np.asarray(source(x, yq), dtype=float)
        if values.shape != yq.shape:
            raise ValueError("source(x,y) must return an array with y's shape")
        return Phi_q @ (wq * values)

    def rhs(x, state):
        X = state[:d]
        V = state[d:2*d]
        P = state[2*d:2*d+d*d].reshape(d, d)
        Q = state[2*d+d*d:].reshape(d, d)

        n_q = X @ Phi_q
        F = Phi_q @ (wq * growth(n_q))
        JF = (Phi_q * (wq * growth_prime(n_q))) @ Phi_q.T
        H = np.diag(q**2) - JF
        S = projected_source(x)

        X_rhs = V
        V_rhs = q**2 * X - F - S
        P_rhs = Q
        Q_rhs = H @ P
        return np.concatenate((X_rhs, V_rhs, P_rhs.ravel(), Q_rhs.ravel()))

    def integrate(a0):
        state0 = np.concatenate((a0, np.zeros(d), np.eye(d).ravel(), np.zeros((d, d)).ravel(),))
        sol = solve_ivp(rhs, (0.0, LX), state0, method="DOP853", dense_output=True, rtol=rtol, atol=atol,)
        if not sol.success:
            raise RuntimeError("IVP integration failed: " + sol.message)
        return sol

    last_norm = np.inf
    for iteration in range(max_newton_iter):
        sol = integrate(a)
        end = sol.y[:, -1]
        R = end[d:2*d]
        J_R = end[2*d+d*d:].reshape(d, d)
        norm_R = float(np.linalg.norm(R, ord=np.inf))

        if norm_R < newton_tolerance:
            x_mesh = np.linspace(0.0, LX, 201)
            vals = sol.sol(x_mesh)
            return KantorovichResult(M=M, sbar=float(sbar), coefficients_at_west=a.copy(), x_mesh=x_mesh, coefficient_values=vals[:d], shooting_residual=norm_R,
                                     newton_iterations=iteration, solver=sol, q=q, phi_y=Phi_q, y_quad=yq, y_weights=wq, source=source)

        try:
            delta = np.linalg.solve(J_R, R)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("Singular shooting Jacobian. Near a bifurcation, use a branch-specific seed or pseudo-arclength correction.") from exc

        # Damped Newton step to avoid increasing the shooting residual.
        accepted = False
        damping = 1.0
        for _ in range(12):
            trial_a = a - damping * delta
            trial_sol = integrate(trial_a)
            trial_R = trial_sol.y[d:2*d, -1]
            trial_norm = float(np.linalg.norm(trial_R, ord=np.inf))
            if trial_norm < norm_R:
                a = trial_a
                last_norm = trial_norm
                accepted = True
                break
            damping *= 0.5

        if not accepted:
            raise RuntimeError("Damped Newton correction failed. Reduce the continuation step or provide a closer initial guess.")

    raise RuntimeError(f"Newton did not converge; last residual={last_norm:.3e}")


def independent_residual(result, nx=121, ny=101):
    """
    Evaluate the original 2-D PDE residual on a separate tensor grid.
    This is an independent post-solve diagnostic, not the projected shooting residual.
    """
    x = np.linspace(0.0, LX, nx)
    y = np.linspace(0.0, LY, ny)
    Xcoef, _ = result.coefficients(x)
    d = result.M + 1
    Phi = cosine_basis(result.M, y)

    n = Xcoef.T @ Phi
    nyy = np.zeros_like(n)
    for k in range(d):
        nyy += (-result.q[k]**2) * Xcoef[k, :, None] * Phi[k, None, :]

    zq, wq = np.polynomial.legendre.leggauss(200)
    yq = 0.5 * LY * (zq + 1.0)
    wq = 0.5 * LY * wq
    Phiq = cosine_basis(result.M, yq)
    nxx = np.zeros_like(n)
    for ix, xx in enumerate(x):
        Xc = Xcoef[:, ix]
        nq = Xc @ Phiq
        F = Phiq @ (wq * growth(nq))
        S = np.zeros(d)
        S[0] = result.sbar * np.sqrt(LY)
        Xdd = result.q**2 * Xc - F - S
        nxx[ix, :] = Xdd @ Phi

    source_grid = np.empty_like(n)
    for ix, xx in enumerate(x):
        Xc = Xcoef[:, ix]
        nq = Xc @ Phiq
        F = Phiq @ (wq * growth(nq))

        if result.source is None:
            S = np.zeros(d)
            S[0] = result.sbar * np.sqrt(LY)
            source_grid[ix, :] = result.sbar
        else:
            s_quad = np.asarray(result.source(xx, yq), dtype=float)
            if s_quad.shape != yq.shape:
                raise ValueError("source(x,y) must return an array with y's shape")
            S = Phiq @ (wq * s_quad)

            s_eval = np.asarray(result.source(xx, y), dtype=float)
            if s_eval.shape != y.shape:
                raise ValueError("source(x,y) must return an array with y's shape")
            source_grid[ix, :] = s_eval

        Xdd = result.q**2 * Xc - F - S
        nxx[ix, :] = Xdd @ Phi

    residual = nxx + nyy + growth(n) + source_grid
    # residual = nxx + nyy + growth(n) + result.sbar
    return x, y, n, residual


def demo():
    # Test 1. Constant
    n_h = 0.8611140921446447
    a_const = np.array([n_h * np.sqrt(LY), 0.0])
    rc = solve_kantorovich_shooting(sbar=0.158, M=1, initial_coefficients=a_const)
    x_test = np.linspace(0.0, LX, 101)
    y_test = np.linspace(0.0, LY, 51)
    N = rc.density(x_test, y_test)
    print("Constant solution validation")
    print(" - expected n =", n_h)
    print(" - computed min n =", np.min(N))
    print(" - computed max n =", np.max(N))
    print(" - shooting residual =", f"{rc.shooting_residual:.3e}")
    print(" - x-boundary flux =", f"{rc.x_flux_residual():.3e}")

    # Test 2. 1-D profile with higher density in the west, repeat it at every latitude
    # The team 1a-1b reference west-high profile at sbar=0.158
    a_west = 1.1394649806
    a0 = np.array([a_west * np.sqrt(LY)])
    # Test 2.0: M=0 must reproduce the known 1-D profile from 1b
    r0 = solve_kantorovich_shooting(sbar=0.158, M=0, initial_coefficients=a0)
    x = np.linspace(0.0, LX, 201)
    n0 = r0.density(x, np.array([0.0]))[:, 0]
    print("\nM=0 validation")
    print(" - n(0) =", f"{n0[0]:.10f}")
    print(" - n(pi) =", f"{n0[-1]:.10f}")
    print(" - shooting residual =", f"{r0.shooting_residual:.3e}")
    print(" - x-boundary flux =", f"{r0.x_flux_residual():.3e}")
    # Test 2: add the first transverse mode. The lifted 1-D solution remains an exact 2-D solution, so X_1 must remain approximately zero
    a1 = np.array([a_west * np.sqrt(LY), 0.0])
    r1 = solve_kantorovich_shooting(sbar=0.158, M=1, initial_coefficients=a1)
    print("M=1 lifted-profile validation")
    print(f" - west coefficients = {r1.coefficients_at_west}")
    print(f" - shooting residual = {r1.shooting_residual:.3e}")
    print(f" - x-boundary flux = {r1.x_flux_residual():.3e}")
    # Independent residual check for the original PDE.
    _, _, _, R = independent_residual(r1)
    print(f" - independent PDE residual, max norm = {np.max(np.abs(R)):.3e}")
    # Display the 2D solution at several latitudes
    y_samples = np.array([0.0, LY / 4.0, LY / 2.0, 3.0 * LY / 4.0, LY])
    n1 = r1.density(x, y_samples)
    print("M=1 density values at different latitudes")
    print("Latitude       n(0,y)       n(pi,y)")
    for j, y_value in enumerate(y_samples):
        print(f"{y_value:8.4f}   {n1[0, j]:.10f}   {n1[-1, j]:.10f}")

    # Test 3. Small transverse perturbation 
    eta = 0.01
    a_perturbed = np.array([a_west * np.sqrt(LY), eta * np.sqrt(LY / 2.0)])
    rp = solve_kantorovich_shooting(sbar=0.158, M=1, initial_coefficients=a_perturbed)
    print("\nTransverse perturbation validation")
    print(" - west coefficients =", rp.coefficients_at_west)
    print(" - shooting residual =", f"{rp.shooting_residual:.3e}")
    print(" - x-boundary flux =", f"{rp.x_flux_residual():.3e}")
    _, _, _, R = independent_residual(rp)
    print(f" - independent PDE residual, max norm = {np.max(np.abs(R)):.3e}")
    # Display the solution at a few x positions and latitudes
    x_samples = np.array([0.0, LX / 2.0, LX])
    y_samples = np.array([0.0, LY / 4.0, LY / 2.0, 3.0 * LY / 4.0, LY])
    n2 = rp.density(x_samples, y_samples)
    print("Density values")
    print("             South       Quarter       Middle       Three-quarter       North")
    for i, x_value in enumerate(x_samples):
        print(f"x={x_value:.4f}   " + "   ".join(f"{value:.10f}" for value in n2[i, :]))

    return rc, r0, r1, rp


if __name__ == "__main__":
    demo()
