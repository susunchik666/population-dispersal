from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, simpson
from scipy.optimize import brentq, root
L = np.pi
RTOL = 2e-11
X = np.linspace(0, L, 401)
OUT = Path(__file__).resolve().parent / 'results'
S0, S1, EPS = (0.251, 0.195, 0.003)
SC = -1.16 * (-2 / np.sqrt(87) - (-2 / np.sqrt(87)) ** 3)

def growth(n):
    return -1.16 * n * (n - 1) * (n - 2)

def growth_prime(n):
    return -1.16 * (3 * n * n - 6 * n + 2)

def source(x, s, e):
    return s + e * np.cos(x)

def shoot(a, s, e=0, rtol=RTOL, dense=True):

    def rhs(x, z):
        n, v, w, b, p, c = z
        return [v, -growth(n) - source(x, s, e), b, -growth_prime(n) * w, c, -growth_prime(n) * p - 1]
    sol = solve_ivp(rhs, [0, L], [a, 0, 1, 0, 0, 0], method='DOP853', rtol=rtol, atol=rtol / 20, dense_output=dense)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol

def residual(a, s, e=0, rtol=RTOL):
    z = shoot(a, s, e, rtol, False).y[:, -1]
    return (z[1], z[3], z[5])

def correct(a, s, e=0, rtol=RTOL):
    for i in range(25):
        r, ra, _ = residual(a, s, e, rtol)
        if abs(r) < 2e-12:
            return a
        if abs(ra) < 1e-12:
            raise RuntimeError('Singular correction')
        da = np.clip(-r / ra, -0.08, 0.08)
        for k in range(12):
            b = a + da * 2 ** (-k)
            try:
                rb = residual(b, s, e, rtol)[0]
            except RuntimeError:
                continue
            if abs(rb) < abs(r):
                a = b
                break
        else:
            raise RuntimeError('Newton line search failed')
    raise RuntimeError('Newton did not converge')

def homogeneous(s):
    return brentq(lambda a: growth(a) + s, 0.5, 1.1, xtol=2e-14)

def measure(a, s, e, rtol=RTOL):
    sol = shoot(a, s, e, rtol)
    n, v, *_ = sol.sol(X)
    return (dict(s_bar=s, epsilon=e, a=a, n_pi=n[-1], A=a - n[-1], boundary_residual=abs(v[-1]), balance_residual=abs(simpson(growth(n) + source(X, s, e), x=X)), mean_release=simpson(source(X, s, e), x=X) / L, min_release=s - abs(e), mean_density=simpson(n, x=X) / L, min_density=n.min()), n)

def reference():
    return {'homogeneous': homogeneous(S1), 'east': correct(0.60137916, S1), 'west': correct(1.03317868, S1)}

def route(sign, eps=EPS, steps=40, rtol=RTOL):
    a = homogeneous(S0)
    rows = []
    profiles = []
    stages = [('enable', np.full(steps + 1, S0), np.linspace(0, sign * eps, steps + 1)), ('lower_mean', np.linspace(S0, S1, steps + 1), np.full(steps + 1, sign * eps)), ('disable', np.full(steps + 1, S1), np.linspace(sign * eps, 0, steps + 1))]
    for j, (stage, ss, ee) in enumerate(stages):
        for i, (s, e) in enumerate(zip(ss, ee)):
            if j and i == 0:
                continue
            old = a
            a = correct(a, s, e, rtol)
            m, n = measure(a, s, e, rtol)
            m.update(stage=stage, step=len(rows), delta_a=abs(a - old))
            rows.append(m)
            profiles.append(n)
            assert m['min_release'] >= 0 and m['min_density'] >= 0
    return (rows, np.array(profiles))

def arc(seed, e, direction, ds=0.006, smin=0.17, smax=0.279, max_steps=500):
    p = np.array(seed, dtype=float)
    rows = []
    old_t = None
    for _ in range(max_steps):
        a, s = p
        m, _ = measure(a, s, e)
        rows.append(m)
        r, ra, rs = residual(a, s, e)
        t = np.array([-rs, ra])
        t /= np.linalg.norm(t)
        if old_t is None:
            if t[1] * direction < 0:
                t = -t
        elif np.dot(t, old_t) < 0:
            t = -t
        if len(rows) > 2 and (not smin <= s <= smax):
            break
        pred = p + ds * t

        def eq(q):
            return [residual(*q, e)[0], np.dot(q - pred, t)]

        def jac(q):
            return np.array([residual(*q, e)[1:], t])
        q = root(eq, pred, jac=jac, tol=1e-10)
        if np.linalg.norm(eq(q.x), np.inf) > 1e-09 or np.linalg.norm(q.x - p) > 2 * ds:
            raise RuntimeError('Arc correction failed')
        p = q.x
        old_t = t
    else:
        raise RuntimeError('Arc iteration cap')
    return rows

def curve(seed, e):
    return arc(seed, e, -1)[::-1] + arc(seed, e, 1)[1:]

def fold(guess, e):
    sol = root(lambda p: residual(*p, e)[:2], guess, tol=1e-10)
    if np.linalg.norm(residual(*sol.x, e)[:2], np.inf) > 1e-09:
        raise RuntimeError('Fold refinement failed')
    return sol.x

def save_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main():
    OUT.mkdir(exist_ok=True)
    refs = reference()
    refp = {k: measure(a, S1, 0)[1] for k, a in refs.items()}
    routes = {}
    summaries = []
    distances = []
    curves = {}
    folds = []
    for sign in [1, -1]:
        name = 'plus' if sign == 1 else 'minus'
        rows, profiles = route(sign)
        routes[name] = (rows, profiles)
        save_csv(f'route_{name}.csv', rows)
        end = rows[-1]
        d = {k: float(np.max(np.abs(profiles[-1] - v))) for k, v in refp.items()}
        best = min(d, key=d.get)
        summaries.append(dict(route=name, branch=best, **end, max_step=max((r['delta_a'] for r in rows)), max_boundary=max((r['boundary_residual'] for r in rows)), max_balance=max((r['balance_residual'] for r in rows))))
        distances.append(dict(route=name, **d))
        print(name, best, end, 'distances', d, flush=True)
        np.savez_compressed(OUT / f'route_{name}.npz', x=X, profiles=profiles, s_bar=[r['s_bar'] for r in rows], epsilon=[r['epsilon'] for r in rows])
        e = sign * EPS
        a = rows[40]['a']
        main_curve = curve((a, S0), e)
        a = refs['east' if sign == 1 else 'west']
        for ee in np.linspace(0, e, 21):
            a = correct(a, S1, ee)
        det_curve = curve((a, S1), e)
        curves[name] = (main_curve, det_curve)
        for typ, c in zip(['connected', 'detached'], curves[name]):
            save_csv(f'diagram_{name}_{typ}.csv', c)
        j = max(range(len(det_curve)), key=lambda i: det_curve[i]['s_bar'])
        guess = [det_curve[j]['a'], det_curve[j]['s_bar']]
        af, sf = fold(guess, e)
        mf, _ = measure(af, sf, e)
        folds.append(dict(route=name, **mf, Ra=residual(af, sf, e)[1]))
        print('fold', name, af, sf, flush=True)
    save_csv('summary.csv', summaries)
    save_csv('distances.csv', distances)
    save_csv('folds.csv', folds)
    rates = np.r_[np.linspace(0.17, S1, 21), SC - np.geomspace(SC - S1, 1e-06, 70)[1:]]
    uniform = []
    for name in ['west', 'east']:
        a = refs[name]
        back = []
        for s in rates[rates <= S1][::-1]:
            a = correct(a, s)
            back.append(measure(a, s, 0)[0])
        a = refs[name]
        forward = []
        for s in rates[rates > S1]:
            a = correct(a, s)
            forward.append(measure(a, s, 0)[0])
        uniform.append(back[::-1] + forward)
        save_csv(f'uniform_{name}.csv', uniform[-1])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(0, color='0.5', label='uniform: homogeneous')
    for i, c in enumerate(uniform):
        ax.plot([r['s_bar'] for r in c] + [SC], [r['A'] for r in c] + [0], color='0.4', ls='--', label='uniform: nonuniform branches' if i == 0 else None)
    for name, color in [('plus', 'tab:blue'), ('minus', 'tab:orange')]:
        for typ, c in zip(['connected', 'detached'], curves[name]):
            ax.plot([r['s_bar'] for r in c], [r['A'] for r in c], color=color, ls='-' if typ == 'connected' else ':', label=f'{name} {typ}')
    ax.scatter([SC], [0], c='k', s=25)
    ax.scatter([r['s_bar'] for r in folds], [r['A'] for r in folds], marker='x', c='k', label='folds')
    ax.set(xlim=(0.17, 0.279), xlabel='Mean release rate', ylabel='A = n(0) - n(pi)', title='Unfolding the 1D pitchfork')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'bifurcation.png', dpi=180)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for name, (rows, p) in routes.items():
        axs[0].plot([r['s_bar'] for r in rows], [r['epsilon'] for r in rows], label=name)
        axs[1].plot([r['step'] for r in rows], [r['A'] for r in rows], label=name)
    axs[0].set(xlabel='Mean release rate', ylabel='epsilon')
    axs[1].set(xlabel='Continuation step', ylabel='A')
    for ax in axs:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / 'routes.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, p in refp.items():
        ax.plot(X / L, p, ls='--', label=f'1b {name}')
    for name, (_, p) in routes.items():
        ax.plot(X / L, p[-1], ls=':', lw=3, label=f'route {name}')
    ax.axhline(1, color='0.6', ls=':')
    ax.set(xlabel='x / pi (west to east)', ylabel='n(x)', title='Final profiles: mean release 0.195, epsilon = 0')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'profiles.png', dpi=180)
    plt.close(fig)
    refl = np.max(np.abs(routes['plus'][1] - routes['minus'][1][:, ::-1]))
    print('reflection error', refl, flush=True)
    checks = []
    for sign in [1, -1]:
        name = 'plus' if sign == 1 else 'minus'
        r, p = route(sign, steps=80, rtol=RTOL / 10)
        checks.append(dict(route=name, final_max_difference=float(np.max(np.abs(p[-1] - routes[name][1][-1]))), max_boundary=max((z['boundary_residual'] for z in r)), max_balance=max((z['balance_residual'] for z in r))))
    save_csv('refinement.csv', checks)
    save_csv('checks.csv', [dict(max_reflection_error=refl)])
if __name__ == '__main__':
    main()
