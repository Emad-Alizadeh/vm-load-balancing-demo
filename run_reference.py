"""Runnable NumPy reference for the MATLAB scheduling demo."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ("GPC-reconstructed", "GA", "TLBO")
DEFAULT_SEEDS = (11, 29, 47, 71, 101)


def fixture(root=ROOT):
    p = np.loadtxt(root / "data/processing_ms.csv", delimiter=",", dtype=np.int64)
    s = np.loadtxt(root / "data/setup_ms.csv", delimiter=",", dtype=np.int64)
    if p.shape != (60, 6) or s.shape != (360, 60):
        raise ValueError("Unexpected shared fixture dimensions")
    if np.any(p <= 0) or np.any(s < 0):
        raise ValueError("Invalid fixture times")
    return p, s.reshape(6, 60, 60)


def objective(keys, p, setup, details=False):
    """Stable random-key decoding, one task per slot, no initial setup."""
    n, m = p.shape
    order = np.argsort(keys, kind="stable")
    bounds = np.r_[-1, np.flatnonzero(order >= n), len(order)]
    last = 0
    schedule = []
    for vm, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        tasks = order[lo + 1 : hi]
        if not len(tasks):
            continue
        durations = p[tasks, vm]
        gaps = setup[vm, tasks[:-1], tasks[1:]]
        if details:
            finish = np.cumsum(durations + np.r_[0, gaps])
            for seq, (task, duration, end) in enumerate(zip(tasks, durations, finish), 1):
                schedule.append((vm + 1, seq, int(task + 1), int(end - duration), int(end)))
        last = max(last, int(durations.sum() + gaps.sum()))
    return (last, schedule) if details else last


def clip(x):
    return np.clip(x, 0, 1)


def inversion(x, rng):
    y = x.copy()
    lo, hi = sorted(rng.choice(len(x), 2, replace=False))
    y[lo : hi + 1] = y[lo : hi + 1][::-1]
    return y


def cross(a, b, rng):
    d = len(a)
    k = rng.integers(3)
    if k == 0:
        q = rng.integers(1, d)
        return np.r_[a[:q], b[q:]], np.r_[b[:q], a[q:]]
    if k == 1:
        lo, hi = sorted(rng.choice(d, 2, replace=False) + 1)
        return np.r_[a[:lo], b[lo:hi], a[hi:]], np.r_[b[:lo], a[lo:hi], b[hi:]]
    alpha = rng.uniform(-0.1, 1.1, d)
    return alpha * a + (1 - alpha) * b, alpha * b + (1 - alpha) * a


def optimize(method, initial, budget, seed, p, setup):
    rng = np.random.default_rng(seed)
    pop = initial.copy()
    npop, d = pop.shape
    history = []
    best = float("inf")
    best_x = None

    def score(x):
        nonlocal best, best_x
        if len(history) == budget:
            return float("inf")
        v = objective(x, p, setup)
        if v < best:
            best, best_x = v, x.copy()
        history.append(best)
        return v

    costs = np.array([score(x) for x in pop], dtype=float)

    def try_replace(i, y):
        c = score(y)
        if c < costs[i]:
            pop[i], costs[i] = y, c

    def local_pass():
        for i in range(npop):
            for _ in range(5):
                if len(history) == budget:
                    return
                x = pop[i]
                if rng.integers(2) == 0:
                    y = inversion(x, rng)
                else:
                    y = x.copy()
                    j = rng.integers(d)
                    y[j] = 1 - y[j]
                try_replace(i, y)

    def tournament():
        chosen = rng.choice(npop, 5, replace=False)
        return chosen[np.argmin(costs[chosen])]

    theta = np.deg2rad(14)
    while len(history) < budget:
        if method == 0:
            for i in range(npop):
                if len(history) == budget:
                    break
                x = pop[i].copy()
                v0, mu = rng.random(), rng.uniform(1, 10)
                displacement = v0**2 / (2 * 9.8 * (np.sin(theta) + mu * np.cos(theta)))
                movement = v0**2 / (2 * 9.8 * np.sin(theta))
                moved = clip((x + displacement) * (movement * rng.uniform(-0.5, 0.5, d)))
                mask = rng.random(d) <= 0.5
                mask[rng.integers(d)] = True
                moved[~mask] = x[~mask]
                try_replace(i, moved)
                anchor = pop[i].copy()
                ix = rng.choice(d, 2, replace=False)
                swapped = anchor.copy()
                swapped[ix] = swapped[ix[::-1]]
                try_replace(i, swapped)
                try_replace(i, inversion(anchor, rng))
        elif method == 1:
            extra = np.zeros_like(pop)
            extra_cost = np.full(npop, np.inf)
            for i in range(0, 40, 2):
                children = cross(pop[tournament()], pop[tournament()], rng)
                for k, child in enumerate(children, i):
                    extra[k] = clip(child)
                    extra_cost[k] = score(extra[k])
            for i in range(40, 50):
                y = pop[rng.integers(npop)].copy()
                ix = rng.choice(d, int(np.floor(0.6 * d + 0.5)), replace=False)
                y[ix] += 0.1 * rng.normal(size=len(ix))
                extra[i] = clip(y)
                extra_cost[i] = score(extra[i])
            local_pass()
            combined = np.r_[costs, extra_cost]
            ix = np.argsort(combined, kind="stable")[:npop]
            pop, costs = np.r_[pop, extra][ix], combined[ix]
        else:
            mean = pop.mean(axis=0)
            teacher = pop[np.argmin(costs)].copy()
            for i in range(npop):
                y = clip(pop[i] + rng.random() * rng.integers(1, 3) * (teacher - mean))
                try_replace(i, y)
            for i in range(npop):
                j = rng.integers(npop - 1)
                j += j >= i
                diff = pop[i] - pop[j]
                if costs[i] >= costs[j]:
                    diff = -diff
                try_replace(i, clip(pop[i] + rng.random() * rng.integers(1, 3) * diff))
            local_pass()
    return np.asarray(history), best_x


def write_csv(out, name, headers, rows):
    with (out / name).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(headers.split(","))
        writer.writerows(rows)


def run(out, budget, seeds, plot):
    if budget < 51 or not seeds or len(set(seeds)) != len(seeds) or not all(0 <= s < 2**32 for s in seeds):
        raise ValueError("Use budget >= 51 and unique seeds in 0..2^32-1")
    p, setup = fixture()
    history = np.empty((3, len(seeds), budget), dtype=np.int64)
    schedule_rows = []
    for si, seed in enumerate(seeds):
        initial = np.random.default_rng(seed).random((50, sum(p.shape) - 1))
        for ai, method in enumerate(METHODS):
            trace, keys = optimize(ai, initial, budget, seed, p, setup)
            assert trace.shape == (budget,) and np.all(np.diff(trace) <= 0)
            makespan, rows = objective(keys, p, setup, details=True)
            assert makespan == trace[-1] and sorted(r[2] for r in rows) == list(range(1, len(p) + 1))
            verify_schedule(rows, makespan, p, setup)
            history[ai, si] = trace
            if si == 0:
                schedule_rows.extend((method, seed, *r) for r in rows)
    assert np.all(history[:, :, :50] == history[0, :, :50])
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out, "trials.csv", "method,seed,evaluations,makespan_ms",
              ((method, seed, budget, history[ai, si, -1])
               for ai, method in enumerate(METHODS) for si, seed in enumerate(seeds)))
    write_csv(out, "traces.csv", "method,seed,evaluation,best_makespan_ms",
              ((method, seed, e, v) for ai, method in enumerate(METHODS)
               for si, seed in enumerate(seeds) for e, v in enumerate(history[ai, si], 1)))
    write_csv(out, "summary.csv", "method,trials,median_ms,min_ms,max_ms",
              ((method, len(seeds), np.median(v), min(v), max(v))
               for method, v in zip(METHODS, history[:, :, -1])))
    write_csv(out, "example_schedules.csv", "method,seed,vm,position,task,start_ms,finish_ms", schedule_rows)
    if plot:
        plots(out, history, schedule_rows, seeds[0])
    print((out / "summary.csv").read_text(), end="")
    return history


def verify_schedule(rows, makespan, p, setups):
    prev = {}
    for vm, position, task, start, finish in rows:
        prior_pos, prior_task, prior_finish = prev.get(vm, (0, 0, 0))
        assert position == prior_pos + 1
        assert start == (prior_finish + setups[vm-1, prior_task-1, task-1] if prior_pos else 0)
        assert finish - start == p[task-1, vm-1]
        prev[vm] = (position, task, finish)
    assert max(v[2] for v in prev.values()) == makespan


def plots(out, history, schedule_rows, example_seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ("#007e87", "#ba532a", "#5148a8")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    x = np.arange(1, history.shape[-1] + 1)
    for i, method in enumerate(METHODS):
        vals = history[i]
        ax.plot(x, np.median(vals, axis=0), lw=2, color=colors[i], label=method)
        if vals.shape[0] > 1:
            ax.fill_between(x, *np.percentile(vals, [25, 75], axis=0), color=colors[i], alpha=.12)
    ax.set(title="VM scheduling demo: 60 tasks on 6 VMs",
           xlabel="Objective evaluations (includes initialization)", ylabel="Best-so-far makespan (ms)")
    ax.grid(alpha=.22)
    ax.legend(title="Median across seeds")
    fig.savefig(out / "convergence.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for ai, method in enumerate(METHODS):
        ax = axes[ai]
        for name, _, vm, _, task, start, end in schedule_rows:
            if name == method:
                ax.barh(vm, end-start, left=start, height=.70, color=colors[ai], edgecolor="white", linewidth=.45)
        ax.set(yticks=range(1, 7), ylabel="VM", title=method)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    fig.suptitle(f"Example schedules | seed {example_seed}")
    axes[-1].set_xlabel("Time (ms). Blank gaps include setup/idle time.")
    fig.savefig(out / "example_schedules.png", dpi=170)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results_python")
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    run(args.out, args.budget, args.seeds, not args.no_plots)


if __name__ == "__main__":
    main()
