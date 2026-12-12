import numpy as np
import matplotlib.pyplot as plt
from task2 import OUT, residual, measure, save_csv, route
SEEDS = np.linspace(0.56, 1.08, 15)
BUDGET = 35
TOL = 2e-11

def attempt(seed, s, e, known, deflated):
    calls = 0

    def evaluate(a):
        nonlocal calls
        if calls >= BUDGET:
            raise RuntimeError('budget')
        calls += 1
        r, ra, _ = residual(a, s, e)
        if deflated and known:
            d = a - np.array(known)
            if np.min(abs(d)) < 1e-08:
                raise RuntimeError('known root')
            m = 1 + d ** (-2)
            M = np.prod(m)
            log_derivative = np.sum(-2 * d ** (-3) / m)
            return (r, M * r, M * (ra + r * log_derivative))
        return (r, r, ra)
    a = float(seed)
    try:
        r, h, hp = evaluate(a)
        while True:
            if abs(r) < TOL:
                if deflated and any((abs(a - b) < 1e-06 for b in known)):
                    return (None, calls)
                return (a, calls)
            if abs(hp) < 1e-14:
                return (None, calls)
            delta = np.clip(-h / hp, -0.08, 0.08)
            for k in range(10):
                b = a + delta * 2 ** (-k)
                if not 0.48 < b < 1.2:
                    continue
                try:
                    rb, hb, hpb = evaluate(b)
                except RuntimeError:
                    if calls >= BUDGET:
                        return (None, calls)
                    continue
                if abs(hb) < abs(h):
                    a, r, h, hp = (b, rb, hb, hpb)
                    break
            else:
                return (None, calls)
    except RuntimeError:
        return (None, calls)

def main():
    OUT.mkdir(exist_ok=True)
    summary = []
    details = []
    for s, e in [(0.195, 0), (0.225, 0), (0.195, 0.003), (0.225, 0.003), (0.251, 0.003)]:
        for method in ['Newton', 'Deflated Newton']:
            known = []
            calls = 0
            successes = 0
            for i, seed in enumerate(SEEDS):
                a, c = attempt(seed, s, e, known, method == 'Deflated Newton')
                calls += c
                new = False
                if a is not None:
                    successes += 1
                    if not any((abs(a - b) < 1e-06 for b in known)):
                        known.append(a)
                        new = True
                details.append(dict(s_bar=s, epsilon=e, method=method, seed_index=i, seed=seed, root='' if a is None else a, new_root=new, calls=c))
            errs = [measure(a, s, e)[0]['boundary_residual'] for a in known]
            summary.append(dict(s_bar=s, epsilon=e, method=method, starts=len(SEEDS), successful_starts=successes, distinct_roots=len(known), calls=calls, max_residual=max(errs, default=float('nan')), roots=';'.join((f'{a:.10f}' for a in sorted(known)))))
    save_csv('deflation_summary.csv', summary)
    save_csv('deflation_trials.csv', details)
    for row in summary:
        print(row)
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"s={r['s_bar']}\ne={r['epsilon']}" for r in summary[::2]]
    x = np.arange(len(labels))
    for i, method in enumerate(['Newton', 'Deflated Newton']):
        ax.bar(x + (i - 0.5) * 0.35, [r['distinct_roots'] for r in summary if r['method'] == method], 0.35, label=method)
    ax.set_xticks(x, labels)
    ax.set_ylabel('Distinct roots found')
    ax.set_ylim(0, 4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'deflation.png', dpi=180)
    plt.close(fig)
    rows = []
    for e in [0.0005, 0.001, 0.003, 0.006, 0.01]:
        rr, p = route(1, eps=e, steps=80)
        rows.append(dict(epsilon=e, A_after_enable=rr[80]['A'], A_before_disable=rr[160]['A'], A_final=rr[-1]['A'], max_boundary=max((r['boundary_residual'] for r in rr)), max_step=max((r['delta_a'] for r in rr))))
    save_csv('amplitude.csv', rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r['epsilon'] for r in rows], [r['A_after_enable'] for r in rows], 'o-', label='after enabling')
    ax.plot([r['epsilon'] for r in rows], [r['A_before_disable'] for r in rows], 'o-', label='before disabling')
    ax.plot([r['epsilon'] for r in rows], [r['A_final'] for r in rows], 'o-', label='final uniform source')
    ax.set(xlabel='Positive amplitude epsilon', ylabel='A')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'amplitude.png', dpi=180)
    plt.close(fig)
if __name__ == '__main__':
    main()
