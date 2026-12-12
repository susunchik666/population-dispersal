import csv

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

LENGTH = np.pi
TARGETS = np.array([0.158, 0.195, 0.251, 0.279])


def growth(n):
    return -1.16 * n * (n - 1) * (n - 2)


def growth_prime(n):
    return -1.16 * (3 * n**2 - 6 * n + 2)


def shoot(a, s, rtol=2e-11):
    def equations(x, state):
        n, v, w, z = state
        return [v, -growth(n) - s, z, -growth_prime(n) * w]

    result = solve_ivp(
        equations,
        [0, LENGTH],
        [a, 0, 1, 0],
        method="DOP853",
        rtol=rtol,
        atol=rtol / 20,
        dense_output=True,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result


def correct(a, s, rtol):
    for _ in range(20):
        _, residual, _, derivative = shoot(a, s, rtol).y[:, -1]
        if abs(residual) < 1e-14:
            return a
        if abs(derivative) < 1e-13:
            break
        a -= residual / derivative
    raise RuntimeError(f"Unresolved fixed-parameter correction at s={s}")


def homogeneous(s):
    return brentq(lambda a: growth(a) + s, 0.5, 1.1, xtol=2e-14)


def locate_critical(rtol):
    def on_branch(s):
        a = homogeneous(s)
        return shoot(a, s, rtol).y[3, -1]

    return brentq(on_branch, 0.22, 0.26, xtol=5e-14)


def search_circle(a_c, s_c, radius, rtol):
    def point(theta):
        return a_c + radius * np.cos(theta), s_c + radius * np.sin(theta)

    def cut(theta):
        return shoot(*point(theta), rtol).y[1, -1]

    grid = np.linspace(0, 2 * np.pi, 257)
    values = np.array([cut(theta) for theta in grid])
    roots = []
    for lo, hi, r_lo, r_hi in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if r_lo == 0:
            roots.append(lo)
        elif r_lo * r_hi < 0:
            roots.append(brentq(cut, lo, hi, xtol=5e-14))

    points = []
    for theta in roots:
        a, s = point(theta)
        if any(np.linalg.norm(np.array([a, s]) - np.array(item[:2])) < 1e-10 for item in points):
            continue
        endpoint = shoot(a, s, rtol).y[:, -1]
        points.append((a, s, a - endpoint[0], endpoint[1]))

    return sorted(points, key=lambda item: item[2])


def trace(start_a, start_s, s_c, rtol, extra_grid):
    if start_s <= max(extra_grid):
        raise ValueError("Comparison below branch start expected")
    graded = s_c - np.geomspace(s_c - start_s, s_c, 101)[1:-1]
    grid = np.unique(np.r_[np.linspace(0, start_s, 81), graded, extra_grid])[::-1]
    history = [(start_s, start_a)]
    start_sign = start_a - shoot(start_a, start_s, rtol).y[0, -1]
    for s in grid[1:]:
        s_last, a_last = history[-1]
        guess = a_last
        if len(history) >= 2:
            s_earlier, a_earlier = history[-2]
            guess += (s - s_last) * (a_last - a_earlier) / (s_last - s_earlier)
        a = correct(guess, s, rtol)
        new_solution = shoot(a, s, rtol)
        amplitude = a - new_solution.y[0, -1]
        if start_sign * amplitude <= 0 or abs(amplitude) < 1e-4:
            raise RuntimeError(f"The corrector left the starting branch at s={s}")
        history.append((s, a))
    return dict(history)


def compute(rtol=2e-11, radius=0.01, chart_segments=12):
    homogeneous_grid = np.unique(np.r_[np.linspace(0, 0.279, 141), TARGETS])
    homogeneous_branch = {}
    a = 1.0
    for s in homogeneous_grid:
        a = correct(a, s, rtol)
        homogeneous_branch[s] = a

    s_c = locate_critical(rtol)
    a_c = homogeneous(s_c)
    cuts = search_circle(a_c, s_c, radius, rtol)
    seeds = [row for row in cuts if abs(row[2]) > 1e-5]
    if len(cuts) != 4 or len(seeds) != 2:
        raise RuntimeError("The circle did not resolve four intersections")

    chart_grid = np.linspace(0, s_c, chart_segments + 1)
    extra_grid = np.r_[chart_grid[:-1], 0.158, 0.195]
    east, west = [trace(a, s, s_c, rtol, extra_grid) for a, s, *_ in seeds]
    return a_c, s_c, cuts, homogeneous_branch, west, east, chart_grid


def main():
    from pathlib import Path
    Path("results").mkdir(exist_ok=True)
    rtol = 2e-11
    a_c, s_c, intersections, homogeneous_branch, west, east, _ = compute(rtol)
    print(f"Critical point: s={s_c:.10f}, n={a_c:.10f}")
    print("Sphere intersections as (n(0), s, n(0) - n(pi), residual):")
    for intersection in intersections:
        print(intersection)

    profiles = [
        ("homogeneous", 0.195, homogeneous_branch[0.195]),
        ("west", 0.195, west[0.195]),
        ("east", 0.195, east[0.195]),
        ("west", 0.158, west[0.158]),
        ("homogeneous", 0.251, homogeneous_branch[0.251]),
    ]
    x = np.linspace(0, LENGTH, 201)
    fig, axis = plt.subplots()
    with open("lab1a_1b_reference_profiles.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["branch", "s_bar", "x", "n", "n_x"])
        for name, s, a in profiles:
            trial = shoot(a, s, rtol)
            n, v, _, _ = trial.sol(x)
            writer.writerows((name, s, point, value, slope)
                             for point, value, slope in zip(x, n, v))
            if s == 0.195:
                axis.plot(x, n, label=name)
                print(f"{name}: s={s}, n(0)={n[0]:.10f}, n(pi)={n[-1]:.10f}")
    axis.axhline(1, color="0.5", linestyle=":", label="n=1")
    axis.set(xlabel="x", ylabel="n(x)", title="Stationary profiles at s_bar=0.195")
    axis.legend()
    fig.savefig("lab1a_1b_profiles.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots()
    hs = sorted(homogeneous_branch)
    np.savetxt("results/homogeneous.csv", [(s,homogeneous_branch[s]) for s in hs],delimiter=",",header="mean,a",comments="")
    np.savetxt("results/circle.csv", intersections,delimiter=",",header="a,mean,A,R",comments="")
    axis.plot(hs, np.zeros(len(hs)), label="homogeneous")
    for name, branch in [("west", west), ("east", east)]:
        rates = sorted(branch)
        amplitudes = [branch[s] - shoot(branch[s], s, rtol).y[0, -1] for s in rates]
        np.savetxt(f"results/strip_{name}.csv",np.c_[rates+[s_c],amplitudes+[0]],delimiter=",",header="mean,A",comments="")
        axis.plot(rates + [s_c], amplitudes + [0], label=name)
    axis.scatter([s_c], [0], color="black", label="critical point", zorder=4)
    axis.set(xlabel="s_bar", ylabel="n(0) - n(pi)", title="Bifurcation diagram")
    axis.set_xlim(0, 0.279)
    axis.legend()
    fig.savefig("lab1a_1b_bifurcation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
