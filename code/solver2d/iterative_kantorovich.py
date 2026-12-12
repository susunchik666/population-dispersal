"""
Two-dimensional Iterative Generalised Kantorovich--shooting solver
for the stationary population model.

Equation:
    n_xx + n_yy + f(n) + s(x,y) = 0
    f(n) = -1.16*n*(n-1)*(n-2)

Neumann conditions on all four sides of [0, pi] x [0, pi/sqrt(0.94)].
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

LX = np.pi
LY = np.pi / np.sqrt(0.94)


def growth(n):
    return -1.16 * n * (n - 1.0) * (n - 2.0)


def growth_prime(n):
    return -1.16 * (3.0 * n**2 - 6.0 * n + 2.0)


def cosine_basis(M, y, Ly=LY):
    y = np.asarray(y)
    q = np.arange(M + 1) * np.pi / Ly
    Phi = np.empty((M + 1, y.size))
    Phi[0, :] = 1.0 / np.sqrt(Ly)
    for k in range(1, M + 1):
        Phi[k, :] = np.sqrt(2.0 / Ly) * np.cos(q[k] * y)
    return Phi


class _ProfileInterpolator:
    def __init__(self, x_mesh, X_vals, V_vals):
        self._X_splines = [
            CubicSpline(x_mesh, X_vals[k], bc_type="clamped")
            for k in range(X_vals.shape[0])
        ]
        self._V_splines = [
            CubicSpline(x_mesh, V_vals[k])
            for k in range(V_vals.shape[0])
        ]

    def sol(self, x):
        x_arr = np.asarray(x)
        scalar_input = x_arr.ndim == 0
        x_eval = np.atleast_1d(x_arr)
        X = np.vstack([sp(x_eval) for sp in self._X_splines])
        V = np.vstack([sp(x_eval) for sp in self._V_splines])
        out = np.vstack([X, V])
        return out[:, 0] if scalar_input else out


@dataclass
class KantorovichResult:
    M: int
    sbar: float
    coefficients_at_west: np.ndarray
    x_mesh: np.ndarray
    coefficient_values: np.ndarray
    shooting_residual: float
    outer_iterations: int
    solver: object
    q: np.ndarray
    phi_y: np.ndarray
    y_quad: np.ndarray
    y_weights: np.ndarray
    source: object = None

    def coefficients(self, x):
        values = self.solver.sol(np.asarray(x))
        d = self.M + 1
        return values[:d], values[d:2*d]

    def density(self, x, y):
        X, _ = self.coefficients(np.asarray(x))
        Phi = cosine_basis(self.M, np.asarray(y), LY)
        return X.T @ Phi

    def x_flux_residual(self):
        _, V = self.coefficients(np.array([0.0, LX]))
        return float(np.max(np.abs(V)))

    def wall_flux_residuals(self, nx=121, ny=101):
        x = np.linspace(0.0, LX, nx)
        y = np.linspace(0.0, LY, ny)
        _, V_ends = self.coefficients(np.array([0.0, LX]))
        Phi_y = cosine_basis(self.M, y, LY)
        nx_west = float(np.max(np.abs(V_ends[:, 0] @ Phi_y)))
        nx_east = float(np.max(np.abs(V_ends[:, 1] @ Phi_y)))

        X_grid, _ = self.coefficients(x)
        dPhi_south = np.zeros(self.M + 1)
        dPhi_north = np.zeros(self.M + 1)
        for k in range(1, self.M + 1):
            dPhi_south[k] = -self.q[k] * np.sqrt(2.0 / LY) * np.sin(0.0)
            dPhi_north[k] = -self.q[k] * np.sqrt(2.0 / LY) * np.sin(self.q[k] * LY)

        ny_south = float(np.max(np.abs(X_grid.T @ dPhi_south)))
        ny_north = float(np.max(np.abs(X_grid.T @ dPhi_north)))
        return {"west": nx_west, "east": nx_east, "south": ny_south, "north": ny_north}


def solve_iterative_kantorovich(
    sbar,
    M=1,
    initial_coefficients=None,
    initial_profiles=None,
    source=None,
    ny_quad=160,
    nx_mesh=201,
    rtol=2e-9,
    atol=2e-11,
    newton_tolerance=1e-9,
    max_outer_iter=60,
    max_inner_iter=25,
    relaxation=1.0,
):
    if M < 0:
        raise ValueError("M must be nonnegative.")

    z, w = np.polynomial.legendre.leggauss(ny_quad)
    yq = 0.5 * LY * (z + 1.0)
    wq = 0.5 * LY * w
    Phi_q = cosine_basis(M, yq)
    q = np.arange(M + 1) * np.pi / LY
    d = M + 1

    if initial_coefficients is None:
        initial_coefficients = np.zeros(d)
        initial_coefficients[0] = 0.8 * np.sqrt(LY)
    a = np.asarray(initial_coefficients, dtype=float).copy()
    if a.shape != (d,):
        raise ValueError(f"initial_coefficients must have shape ({d},)")

    x_mesh = np.linspace(0.0, LX, nx_mesh)
    if initial_profiles is not None:
        X_grid = np.asarray(initial_profiles, dtype=float).copy()
        if X_grid.shape != (d, nx_mesh):
            raise ValueError(f"initial_profiles must have shape ({d}, {nx_mesh})")
        a = X_grid[:, 0].copy()
    else:
        X_grid = np.repeat(a[:, None], nx_mesh, axis=1)

    V_grid = np.zeros_like(X_grid)

    def projected_source_j(x, j):
        if source is None:
            return sbar * np.sqrt(LY) if j == 0 else 0.0
        values = np.asarray(source(x, yq), dtype=float)
        if values.shape != yq.shape:
            raise ValueError("source(x,y) must return an array with y's shape")
        return float(Phi_q[j] @ (wq * values))

    outer_diff = np.inf
    east_residual = np.inf

    for outer_iter in range(1, max_outer_iter + 1):
        X_prev_outer = X_grid.copy()

        for j in range(d):
            other_splines = [
                CubicSpline(x_mesh, X_grid[k], bc_type="clamped") if k != j else None
                for k in range(d)
            ]

            def rhs_single_mode(x, state):
                xj, vj, pj, qj = state
                X_x = np.empty(d)
                for k in range(d):
                    X_x[k] = xj if k == j else float(other_splines[k](x))

                n_q = X_x @ Phi_q
                Fj = float(Phi_q[j] @ (wq * growth(n_q)))
                JFj = float((Phi_q[j] ** 2) @ (wq * growth_prime(n_q)))
                Hj = q[j] ** 2 - JFj
                Sj = projected_source_j(x, j)
                return np.array([vj, q[j] ** 2 * xj - Fj - Sj, qj, Hj * pj])

            def integrate_single(aj):
                state0 = np.array([aj, 0.0, 1.0, 0.0])
                sol = solve_ivp(
                    rhs_single_mode,
                    (0.0, LX),
                    state0,
                    method="DOP853",
                    dense_output=True,
                    rtol=rtol,
                    atol=atol,
                )
                if not sol.success:
                    raise RuntimeError(f"1-D IVP failed for mode {j}: " + sol.message)
                return sol

            aj = a[j]
            converged_inner = False
            inner_tol = newton_tolerance * 0.1

            for _ in range(max_inner_iter):
                sol_j = integrate_single(aj)
                end_j = sol_j.y[:, -1]
                Rj, JRj = end_j[1], end_j[3]

                if abs(Rj) < inner_tol:
                    converged_inner = True
                    break
                if abs(JRj) < 1e-14:
                    raise RuntimeError(f"Singular 1-D shooting Jacobian for mode {j}.")

                delta_j = Rj / JRj
                # Limit initial step size to prevent cubic blow-up during shooting
                max_step = 0.25
                if abs(delta_j) > max_step:
                    delta_j = np.sign(delta_j) * max_step

                damping = 1.0
                accepted = False
                for _ in range(20):
                    trial_aj = aj - damping * delta_j
                    try:
                        trial_sol = integrate_single(trial_aj)
                        trial_Rj = trial_sol.y[1, -1]
                        if np.isfinite(trial_Rj) and abs(trial_Rj) < abs(Rj):
                            aj = trial_aj
                            accepted = True
                            break
                    except RuntimeError:
                        # Trial step caused ODE blow-up; shrink damping and retry
                        pass
                    damping *= 0.5

                if not accepted:
                    raise RuntimeError(f"1-D damped Newton failed for mode {j}.")

            if not converged_inner:
                raise RuntimeError(f"1-D Newton did not converge for mode {j}.")

            vals_j = integrate_single(aj).sol(x_mesh)
            X_grid[j] = (1.0 - relaxation) * X_grid[j] + relaxation * vals_j[0]
            V_grid[j] = (1.0 - relaxation) * V_grid[j] + relaxation * vals_j[1]
            a[j] = X_grid[j, 0]

        outer_diff = float(np.max(np.abs(X_grid - X_prev_outer)))
        east_residual = float(np.max(np.abs(V_grid[:, -1])))

        if outer_diff < newton_tolerance and east_residual < newton_tolerance:
            interpolator = _ProfileInterpolator(x_mesh, X_grid, V_grid)
            return KantorovichResult(
                M=M,
                sbar=float(sbar),
                coefficients_at_west=a.copy(),
                x_mesh=x_mesh,
                coefficient_values=X_grid.copy(),
                shooting_residual=east_residual,
                outer_iterations=outer_iter,
                solver=interpolator,
                q=q,
                phi_y=Phi_q,
                y_quad=yq,
                y_weights=wq,
                source=source,
            )

    raise RuntimeError(
        f"Iterative Kantorovich did not converge in {max_outer_iter} sweeps; "
        f"last change={outer_diff:.3e}, east residual={east_residual:.3e}"
    )


def independent_residual(result, nx=121, ny=101):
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
    return x, y, n, residual


def print_wall_fluxes(res, nx=121, ny=101):
    flux = res.wall_flux_residuals(nx=nx, ny=ny)
    print(" - wall fluxes:")
    print(f" - max |n_x(0,y)|  (west)  = {flux['west']:.3e}")
    print(f" - max |n_x(Lx,y)| (east)  = {flux['east']:.3e}")
    print(f" - max |n_y(x,0)|  (south) = {flux['south']:.3e}")
    print(f" - max |n_y(x,Ly)| (north) = {flux['north']:.3e}")


def demo():
    # Test 1: Constant homogeneous solution validation
    n_h = 0.8611140921446447
    a_const = np.array([n_h * np.sqrt(LY), 0.0])
    rc = solve_iterative_kantorovich(sbar=0.158, M=1, initial_coefficients=a_const)
    x_test = np.linspace(0.0, LX, 101)
    y_test = np.linspace(0.0, LY, 51)
    N = rc.density(x_test, y_test)
    print("Constant solution validation")
    print(" - expected n =", n_h)
    print(" - computed min n =", np.min(N))
    print(" - computed max n =", np.max(N))
    print(" - outer iterations =", rc.outer_iterations)
    print(" - shooting residual =", f"{rc.shooting_residual:.3e}")
    print_wall_fluxes(rc)

    # Test 2
    # The team 1a-1b reference west-high profile at sbar=0.158
    a_west = 1.1394649806
    a0 = np.array([a_west * np.sqrt(LY)])
    # Test 2.0: M=0 must reproduce the known 1-D profile from 1b
    r0 = solve_iterative_kantorovich(sbar=0.158, M=0, initial_coefficients=a0)
    x = np.linspace(0.0, LX, 201)
    n0 = r0.density(x, np.array([0.0]))[:, 0]
    print("\nM=0 validation")
    print(" - n(0) =", f"{n0[0]:.10f}")
    print(" - n(pi) =", f"{n0[-1]:.10f}")
    print(" - outer iterations =", r0.outer_iterations)
    print(" - shooting residual =", f"{r0.shooting_residual:.3e}")
    print_wall_fluxes(r0)
    # Test 2.1: M=1. The lifted 1-D solution remains an exact 2-D solution, so X_1 must remain approximately zero
    a1 = np.array([a_west * np.sqrt(LY), 0.0])
    r1 = solve_iterative_kantorovich(sbar=0.158, M=1, initial_coefficients=a1)
    print("\nM=1 lifted-profile validation")
    print(f" - west coefficients = {r1.coefficients_at_west}")
    print(f" - outer iterations = {r1.outer_iterations}")
    print(f" - shooting residual = {r1.shooting_residual:.3e}")
    print_wall_fluxes(r1)
    # Independent residual check for the original PDE
    _, _, _, R = independent_residual(r1)
    print(f" - independent PDE residual, max norm = {np.max(np.abs(R)):.3e}")
    # Display the 2D solution at several latitudes
    y_samples = np.array([0.0, LY / 4.0, LY / 2.0, 3.0 * LY / 4.0, LY])
    n1 = r1.density(x, y_samples)
    print("M=1 density values at different latitudes")
    print("Latitude       n(0,y)       n(pi,y)")
    for j, y_value in enumerate(y_samples):
        print(f"{y_value:8.4f}   {n1[0, j]:.10f}   {n1[-1, j]:.10f}")

    # Test 3: Transverse perturbation validation
    eta = 0.01
    a_perturbed = np.array([a_west * np.sqrt(LY), eta * np.sqrt(LY / 2.0)])
    rp = solve_iterative_kantorovich(sbar=0.158, M=1, initial_coefficients=a_perturbed)
    print("\nTransverse perturbation validation")
    print(" - west coefficients =", rp.coefficients_at_west)
    print(" - outer iterations =", rp.outer_iterations)
    print(" - shooting residual =", f"{rp.shooting_residual:.3e}")
    print_wall_fluxes(rp)
    _, _, _, R = independent_residual(rp)
    print(f" - independent PDE residual, max norm = {np.max(np.abs(R)):.3e}")
    # Display the solution at a few x positions and latitudes
    x_samples = np.array([0.0, LX / 2.0, LX])
    n2 = rp.density(x_samples, y_samples)
    print("Density values")
    print("             South       Quarter       Middle       Three-quarter       North")
    for i, x_value in enumerate(x_samples):
        print(f"x={x_value:.4f}   " + "   ".join(f"{value:.10f}" for value in n2[i, :]))

    # Test 4: Nonuniform spatial source s(x,y) = sbar + eps * cos(pi * y / LY)
    sbar_test = 0.158
    eps = 0.005

    def nonuniform_source(x_val, y_arr):
        return sbar_test + eps * np.cos(np.pi * y_arr / LY)

    rs = solve_iterative_kantorovich(sbar=sbar_test, M=1, initial_coefficients=a_const, source=nonuniform_source)
    print("\nNonuniform source s(x,y) validation")
    print(" - west coefficients =", rs.coefficients_at_west)
    print(" - outer iterations =", rs.outer_iterations)
    print(" - shooting residual =", f"{rs.shooting_residual:.3e}")
    print_wall_fluxes(rs)
    _, _, _, R_nonunif = independent_residual(rs)
    print(f" - independent PDE residual (with s(x,y)), max norm = {np.max(np.abs(R_nonunif)):.3e}")
    ns = rs.density(x_samples, y_samples)
    print("Nonuniform source density values (asymmetric north-south)")
    print("             South       Quarter       Middle       Three-quarter       North")
    for i, x_value in enumerate(x_samples):
        print(f"x={x_value:.4f}   " + "   ".join(f"{value:.10f}" for value in ns[i, :]))

    return rc, r0, r1, rp, rs


if __name__ == "__main__":
    demo()
