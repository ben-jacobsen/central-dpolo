#!/usr/bin/env python3
"""Compare RMSE for Toeplitz and doubling mechanisms under multiparticipation.

The default figure is a 2 x 3 mosaic:

    rows:       b = 1 and b = 100
    columns:    k = 4, 16, and 64

Each panel shows the cumulative RMSE through time ``t`` for

* the exact calibrated and recursive doubling mechanisms;
* Toeplitz factorizations with fixed ``gamma = -3/2`` and ``gamma = -1/2``;
  in each case delta is optimized, and the latter uses a finite monotonicity
  correction;
* one bounded square-root factorization calibrated at the maximum horizon
  (the horizon-sized BISR limit).

The doubling implementation is loaded from ``doubling-trick.py``.  The
``b=1`` calibrated calculation is enabled explicitly for this empirical
comparison; the coauthor's original public entry point retains its default
guard requiring ``b >= 2``.
"""

import argparse
import csv
import math
import multiprocessing
import os
import runpy
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import seaborn as sns
from scipy.optimize import minimize

import radial_sensitivity as rs
import sequences as seq
import singular_approximation as sa
import unified_sensitivity as us

sns.set_style("darkgrid")
sns.set_context("paper")
sns.set(rc={"lines.linewidth": 2.2, "figure.dpi": 160,
           "savefig.dpi": 160})
sns.set(font_scale=0.85)

K_VALUES = (4, 16, 64)
B_VALUES = (1, 100)
CACHE_PATH = Path("toeplitz_rmse_optimization.csv")
OPTIMIZATION_HORIZON = 2**20
EXACT_COEFFICIENT_CUTOFF = 2**20
INVERSE_LAPLACE_DEGREE = 20
DEFAULT_INVERSE_LAPLACE_WORKERS = min(8, os.cpu_count() or 1)
DEFAULT_PLOT_POINTS = 25
HYBRID_PLOT_MULTIPLIER = 10
TOEPLITZ_VARIANTS = (
    "gamma-minus-1.5",
    "gamma-minus-0.5-corrected",
)
CORRECTION_PREFIX = 4096


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-T", type=int, default=2**20,
                        help="power-of-two maximum horizon (default: 2**20)")
    parser.add_argument("--output", default="toeplitz_doubling_comparison.pdf")
    parser.add_argument("--no-cache", action="store_true",
                        help="re-optimize Toeplitz parameters")
    parser.add_argument("--plot-points", type=int, default=DEFAULT_PLOT_POINTS,
                        help="base number of logarithmic plotting points")
    parser.add_argument("--verbose", action="store_true",
                        help="print progress and timing information")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_INVERSE_LAPLACE_WORKERS,
        help=("number of worker processes for independent inverse-Laplace "
              f"evaluations (default: {DEFAULT_INVERSE_LAPLACE_WORKERS}; "
              "use 1 to disable parallelism)"),
    )
    args = parser.parse_args()

    if args.T < 2 or args.T & (args.T - 1):
        parser.error("T must be a power of two and at least 2")
    if args.plot_points < 2:
        parser.error("--plot-points must be at least 2")
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    # Use the denser grid appropriate for the piecewise-defined doubling
    # mechanism, while also placing points immediately around every level
    # boundary.  The same grid is used for all three curves so that the
    # comparisons are pointwise.
    # In the exact-coefficient regime, extra hybrid points are cheap.  Above
    # the cutoff, each nontrivial point may require an inverse-Laplace call,
    # so retain the transition points but avoid multiplying the logarithmic
    # grid unnecessarily.
    grid_points = (args.plot_points * HYBRID_PLOT_MULTIPLIER
                   if args.T <= EXACT_COEFFICIENT_CUTOFF
                   else args.plot_points)
    hybrid_times = plotting_points(args.T, grid_points,
                                   transition_horizon=args.T)
    smooth_times = plotting_points(args.T, args.plot_points)
    doubling = runpy.run_path("doubling-trick.py")
    cache = {} if args.no_cache else read_cache(CACHE_PATH)

    # The large-time branches below use independent inverse-Laplace calls.
    # Keep one pool alive for the whole figure so that each curve does not
    # repeatedly pay process-startup costs.  Exact coefficient calculations
    # never enter the pool.  A process pool is used instead of threads because
    # mpmath's inversion is predominantly Python-level work and therefore is
    # constrained by the GIL in a threaded implementation.
    pool_context = (
        ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_inverse_laplace_worker_init,
            # ``sequences`` initializes FLINT at import time.  Forking after
            # that initialization can inherit native-library locks, whereas
            # spawning gives each worker a clean mpmath/FLINT context.
            mp_context=multiprocessing.get_context("spawn"),
        )
        if args.workers > 1 and args.T > EXACT_COEFFICIENT_CUTOFF
        else nullcontext(None)
    )
    if args.verbose and args.T > EXACT_COEFFICIENT_CUTOFF:
        mode = (f"{args.workers} inverse-Laplace workers"
                if args.workers > 1 else "serial inverse-Laplace evaluation")
        print(f"Using {mode}", flush=True)

    results = {}
    # Scalar inverse-Laplace results are safe to share across all curves in
    # this figure.  In particular, the square-root partial and weighted sums
    # requested by calibrated, recursive, and bounded doubling are often
    # identical.  This parent-owned cache also avoids relying on process-local
    # ``@cache`` state inside individual workers.
    inverse_cache = {}
    with pool_context as inverse_pool:
        for b in B_VALUES:
            for k in K_VALUES:
                started = perf_counter()
                toeplitz_curves = {}
                toeplitz_parameters = {}
                for variant in TOEPLITZ_VARIANTS:
                    gamma, delta = optimize_toeplitz(
                        OPTIMIZATION_HORIZON, k, b, variant, cache=cache,
                        cache_path=CACHE_PATH, no_cache=args.no_cache,
                        verbose=args.verbose)
                    correction = (correction_data(delta, k, b)
                                  if variant == "gamma-minus-0.5-corrected"
                                  else None)
                    right_override = (corrected_sensitivity_sq(
                        gamma, delta, k, b, correction)
                        if correction is not None else None)
                    toeplitz_curves[variant] = toeplitz_curve(
                        args.T, smooth_times, k, b, gamma, delta,
                        args.verbose, right_override=right_override,
                        inverse_pool=inverse_pool,
                        inverse_cache=inverse_cache)
                    toeplitz_parameters[variant] = (gamma, delta)

                doubling_rmse = calibrated_curve(
                    args.T, hybrid_times, k, b, doubling,
                    inverse_pool=inverse_pool,
                    inverse_cache=inverse_cache)
                recursive_rmse = recursive_curve(
                    args.T, hybrid_times, k, doubling,
                    inverse_pool=inverse_pool,
                    inverse_cache=inverse_cache)
                chan_hybrid_rmse = chan_hybrid_curve(
                    args.T, hybrid_times, k, doubling,
                    inverse_pool=inverse_pool,
                    inverse_cache=inverse_cache)

                # The BISR bandwidth p=b(1+ceil(log b)) used by
                # run_calibrated is a *short-counter* choice.  Reusing it for
                # the bounded reference would make the reference depend on b,
                # rather than on the plotted horizon, and gives p=1 when b=1.
                # In that case BISR degenerates to C=I and its RMSE grows like
                # sqrt(T), which is not a meaningful bounded-horizon baseline.
                # A horizon-sized BISR is exactly the square-root factorization
                # on the first T coefficients, so use the direct implementation.
                bounded_rmse = bounded_curve(
                    args.T, smooth_times, k, b, doubling,
                    inverse_pool=inverse_pool,
                    inverse_cache=inverse_cache)

                results[(b, k)] = {
                    "toeplitz-gamma-minus-1.5": toeplitz_curves[
                        "gamma-minus-1.5"],
                    "toeplitz-gamma-minus-0.5": toeplitz_curves[
                        "gamma-minus-0.5-corrected"],
                    "doubling": doubling_rmse,
                    "recursive": recursive_rmse,
                    "chan-hybrid": chan_hybrid_rmse,
                    "bounded": bounded_rmse,
                    "times": {
                        "doubling": hybrid_times,
                        "recursive": hybrid_times,
                        "chan-hybrid": hybrid_times,
                        "bounded": smooth_times,
                        "toeplitz-gamma-minus-1.5": smooth_times,
                        "toeplitz-gamma-minus-0.5": smooth_times,
                    },
                    "parameters": toeplitz_parameters,
                }
                if args.verbose:
                    parameter_text = ", ".join(
                        f"{variant}: ({params[0]:.4f}, {params[1]:.4f})"
                        for variant, params in toeplitz_parameters.items())
                    print(
                        f"Finished b={b}, k={k}: {parameter_text} "
                        f"({perf_counter() - started:.2f}s)",
                        flush=True,
                    )

    plot_results(hybrid_times, results, args.output)
    if args.verbose:
        print(f"Cached {len(inverse_cache)} inverse-Laplace results",
              flush=True)
    print(f"Saved {args.output}")


def read_cache(path):
    if not path.exists():
        return {}
    with path.open(newline="") as stream:
        return {
            (row.get("variant", "unconstrained"), int(row["T"]),
             int(row["k"]), int(row["b"])):
            (float(row["gamma"]), float(row["delta"]))
            for row in csv.DictReader(stream)
        }


def write_cache(path, values):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["variant", "T", "k", "b", "gamma", "delta"],
        )
        writer.writeheader()
        for (variant, T, k, b), (gamma, delta) in sorted(values.items()):
            writer.writerow({"variant": variant, "T": T, "k": k, "b": b,
                             "gamma": repr(gamma), "delta": repr(delta)})


def plotting_points(T, points, transition_horizon=None):
    """Return logarithmic plotting points plus points around level boundaries."""
    T = int(T)
    if T < 1 or points < 2:
        raise ValueError("T must be positive and points must be at least 2")

    samples = np.rint(np.geomspace(1, T, min(T, int(points)))).astype(np.int64)
    required = {1, T}
    if transition_horizon is not None:
        start = 1
        while start <= T:
            for time in (start - 1, start, start + 1):
                if 1 <= time <= T:
                    required.add(time)
            start *= 2
    return np.unique(np.concatenate((samples, np.fromiter(required, dtype=np.int64))))


def _inverse_laplace_worker_init():
    """Keep optional FLINT thread pools from multiplying across workers."""
    try:
        import flint
        flint.ctx.threads = 1
    except ImportError:
        pass


def _partial_sum_worker(task):
    N, gamma, delta = task
    return float(rs.partial_sum(
        int(N), gamma, alpha=-0.5, delta=delta,
        degree=INVERSE_LAPLACE_DEGREE))


def _weighted_sum_worker(task):
    N, gamma, delta = task
    return float(rs.weighted_partial_sum(
        int(N), gamma, alpha=-0.5, delta=delta,
        degree=INVERSE_LAPLACE_DEGREE))


def _participation_sum_worker(task):
    N, count, separation = task
    return float(rs.multi_partial_sum(
        int(N), 0, alpha=-0.5, delta=0, count=int(count),
        separation=int(separation), degree=INVERSE_LAPLACE_DEGREE))


def _inverse_laplace_dispatch_worker(task):
    """Dispatch one tagged transform request in a worker process."""
    kind = task[0]
    if kind == "partial":
        return _partial_sum_worker(task[1:])
    if kind == "weighted":
        return _weighted_sum_worker(task[1:])
    if kind == "participation":
        return _participation_sum_worker(task[1:])
    raise ValueError(f"unknown inverse-Laplace task kind: {kind}")


def _batch_inverse_laplace(tasks, worker, executor, result_cache=None):
    """Evaluate independent transform calls, preserving task order.

    Duplicate requests are collapsed before dispatch.  This matters for the
    level-boundary plotting grid, where neighboring mechanisms can ask for the
    same prefix repeatedly.  The serial path intentionally uses the same
    worker functions as the process path, making ``--workers 1`` a useful
    correctness reference.
    """
    tasks = list(tasks)
    if not tasks:
        return []
    unique = list(dict.fromkeys(tasks))
    if result_cache is None:
        result_cache = {}
    missing = [task for task in unique if task not in result_cache]
    if missing:
        if executor is None:
            values = {task: worker(task) for task in missing}
        else:
            values = dict(zip(
                missing, executor.map(worker, missing, chunksize=1)))
        result_cache.update(values)
    return [result_cache[task] for task in tasks]


def _mixed_inverse_laplace(tasks, inverse_pool=None, result_cache=None):
    """Evaluate a mixed batch of partial, weighted, and participation sums."""
    return _batch_inverse_laplace(
        tasks, _inverse_laplace_dispatch_worker, inverse_pool, result_cache)


def coefficient_partial_sums(Ns, gamma=0, delta=0, inverse_pool=None,
                            inverse_cache=None):
    tasks = [("partial", int(N), gamma, delta) for N in Ns]
    return _mixed_inverse_laplace(
        tasks, inverse_pool=inverse_pool, result_cache=inverse_cache)


def coefficient_weighted_sums(Ns, gamma=0, delta=0, inverse_pool=None,
                             inverse_cache=None):
    tasks = [("weighted", int(N), gamma, delta) for N in Ns]
    return _mixed_inverse_laplace(
        tasks, inverse_pool=inverse_pool, result_cache=inverse_cache)


def participation_partial_sums(tasks, inverse_pool=None, inverse_cache=None):
    normalized = [
        ("participation", int(N), int(count), int(separation))
        for N, count, separation in tasks
    ]
    return _mixed_inverse_laplace(
        normalized, inverse_pool=inverse_pool, result_cache=inverse_cache)


def coefficient_partial_sum(N, gamma=0, delta=0):
    """Finite squared coefficient sum without constructing a long prefix."""
    return float(rs.partial_sum(
        int(N), gamma, alpha=-0.5, delta=delta,
        degree=INVERSE_LAPLACE_DEGREE))


def coefficient_weighted_sum(N, gamma=0, delta=0):
    """Finite weighted squared coefficient sum without constructing a prefix."""
    return float(rs.weighted_partial_sum(
        int(N), gamma, alpha=-0.5, delta=delta,
        degree=INVERSE_LAPLACE_DEGREE))


def participation_partial_sum(N, count, separation):
    """Finite squared norm after multiplying a square-root sequence by P."""
    return float(rs.multi_partial_sum(
        int(N), 0, alpha=-0.5, delta=0, count=int(count),
        separation=int(separation), degree=INVERSE_LAPLACE_DEGREE))


def calibrated_curve(T, times, k, b, doubling, inverse_pool=None,
                    inverse_cache=None):
    """RMSE of the exact calibrated doubling mechanism at arbitrary times.

    ``run_calibrated`` reports only interval endpoints.  This is the same
    calculation at arbitrary positions within each doubling interval, using
    prefix sums of the counter row variances.
    """
    T = int(T)
    times = np.asarray(times, dtype=np.int64)
    levels = int(math.log2(T)) + 1  # include the interval containing t=T
    p = b * (1 + math.ceil(math.log(b)))
    K_b = (k * b).bit_length()
    bisr = doubling["BISR"](p, 2 ** (min(K_b, levels) - 1))
    sqrt = doubling["SquareRoot"]()

    # Gather all large-horizon transform requests before entering the level
    # recurrence.  They are independent, so dispatching them as one batch
    # lets the process pool keep all workers busy.
    transform_tasks = []
    partial_tasks = []
    weighted_tasks = []
    participation_tasks = []
    for level in range(1, levels + 1):
        n = 2 ** (level - 1)
        if n <= EXACT_COEFFICIENT_CUTOFF:
            continue
        partial_task = ("partial", n - 1, 0, 0)
        weighted_task = ("weighted", n - 1, 0, 0)
        partial_tasks.append(partial_task)
        weighted_tasks.append(weighted_task)
        transform_tasks.extend((partial_task, weighted_task))
        mbar = min(k, math.ceil(n / b))
        participation_task = ("participation", n - 1, mbar, b)
        participation_tasks.append(participation_task)
        transform_tasks.append(participation_task)
        selected = (times >= n) & (times <= 2 * n - 1)
        if np.any(selected):
            q = times[selected] - n + 1
            for position in q:
                weighted_task = ("weighted", int(position) - 1, 0, 0)
                weighted_tasks.append(weighted_task)
                transform_tasks.append(weighted_task)
    transform_values = _mixed_inverse_laplace(
        transform_tasks, inverse_pool=inverse_pool,
        result_cache=inverse_cache)
    transform_by_task = dict(zip(transform_tasks, transform_values))
    partial_by_n = {
        task[1]: transform_by_task[task] for task in partial_tasks
    }
    weighted_by_n = {
        task[1]: transform_by_task[task] for task in weighted_tasks
    }
    participation_by_key = {
        (task[1], task[2], task[3]): transform_by_task[task]
        for task in participation_tasks
    }

    cumulative = np.empty(times.size, dtype=float)
    prior = 0.0
    aggregate = 0.0
    for level in range(1, levels + 1):
        n = 2 ** (level - 1)
        if level <= K_b:
            counter, lam = bisr, 0.5
        else:
            counter, lam = sqrt, 1 / (2 * math.sqrt(level))

        mbar = min(k, math.ceil(n / b))
        exact = n <= EXACT_COEFFICIENT_CUTOFF
        if exact:
            S, _, F, _, sens2 = doubling["counter_norms"](
                counter, n, b, mbar)
            tau2 = max(
                k / m * sens2[m - 1] / S for m in range(1, mbar + 1))
        else:
            # All sufficiently large calibrated levels use the square-root
            # counter.  Its coefficients are positive and nonincreasing, so
            # S_m / m is nondecreasing in m; the maximum in tau^2 is therefore
            # attained at m=mbar.  This reduces the large-horizon calculation
            # to one multi-participation inverse-Laplace evaluation.
            S = partial_by_n[n - 1]
            F = weighted_by_n[n - 1]
            sensitivity_sq = participation_by_key[(n - 1, mbar, b)]
            tau2 = k / mbar * sensitivity_sq / S
        alpha = (1 - lam) / tau2
        beta_share = lam / (k * mbar)

        start = n
        stop = 2 * n - 1
        selected = (times >= start) & (times <= stop)
        if np.any(selected):
            q = times[selected] - start + 1
            if exact:
                beta = counter.beta(0, n)
                row_prefix = np.cumsum(beta * beta)
                partial = np.cumsum(row_prefix)[q - 1] * S / alpha
            else:
                partial = np.asarray([
                    weighted_by_n[int(position) - 1] for position in q
                ]) * S / alpha
            cumulative[selected] = prior + partial + q * aggregate

        prior += S * F / alpha + n * aggregate
        aggregate += 1 / beta_share

    return np.sqrt(cumulative / times)


def bounded_curve(T, times, k, b, doubling, inverse_pool=None,
                 inverse_cache=None):
    """RMSE profile for one square-root/BISR mechanism calibrated at horizon T."""
    counter = doubling["SquareRoot"]()
    mbar = min(k, math.ceil(T / b))
    times = np.asarray(times, dtype=np.int64)
    exact_horizon = T <= EXACT_COEFFICIENT_CUTOFF
    if exact_horizon:
        _, _, _, _, sens2 = doubling["counter_norms"](
            counter, T, b, mbar)
        sensitivity_sq = sens2[mbar - 1]
        sensitivity_task = None
    else:
        sensitivity_task = ("participation", T - 1, mbar, b)

    exact_times = times <= EXACT_COEFFICIENT_CUTOFF
    cumulative_rows = np.empty(times.size, dtype=float)
    if np.any(exact_times):
        max_exact = int(times[exact_times][-1])
        beta = counter.beta(0, max_exact)
        row_prefix = np.cumsum(beta * beta)
        cumulative_rows[exact_times] = np.cumsum(row_prefix)[
            times[exact_times] - 1]
    large_indices = np.flatnonzero(~exact_times)
    transform_tasks = ([sensitivity_task]
                       if sensitivity_task is not None else [])
    weighted_tasks = []
    if large_indices.size:
        for index in large_indices:
            weighted_task = ("weighted", int(times[index]) - 1, 0, 0)
            weighted_tasks.append(weighted_task)
            transform_tasks.append(weighted_task)
    if transform_tasks:
        transform_values = _mixed_inverse_laplace(
            transform_tasks, inverse_pool=inverse_pool,
            result_cache=inverse_cache)
        transform_by_task = dict(zip(transform_tasks, transform_values))
        if sensitivity_task is not None:
            sensitivity_sq = transform_by_task[sensitivity_task]
    if large_indices.size:
        large_values = [transform_by_task[task] for task in weighted_tasks]
        for index, value in zip(large_indices, large_values):
            cumulative_rows[index] = value
    return np.sqrt(sensitivity_sq * cumulative_rows / times)


def recursive_curve(T, times, k, doubling, inverse_pool=None,
                    inverse_cache=None):
    """RMSE of the recursive square-root doubling mechanism at arbitrary times."""
    T = int(T)
    times = np.asarray(times, dtype=np.int64)
    levels = int(math.log2(T)) + 1
    sqrt = doubling["SquareRoot"]()
    transform_tasks = []
    partial_tasks = []
    weighted_tasks = []
    for level in range(1, levels + 1):
        n = 2 ** (level - 1)
        if n <= EXACT_COEFFICIENT_CUTOFF:
            continue
        partial_task = ("partial", n - 1, 0, 0)
        weighted_task = ("weighted", n - 1, 0, 0)
        partial_tasks.append(partial_task)
        weighted_tasks.append(weighted_task)
        transform_tasks.extend((partial_task, weighted_task))
        selected = (times >= n) & (times <= 2 * n - 1)
        if np.any(selected):
            q = times[selected] - n + 1
            for position in q:
                weighted_task = ("weighted", int(position) - 1, 0, 0)
                weighted_tasks.append(weighted_task)
                transform_tasks.append(weighted_task)
    transform_values = _mixed_inverse_laplace(
        transform_tasks, inverse_pool=inverse_pool,
        result_cache=inverse_cache)
    transform_by_task = dict(zip(transform_tasks, transform_values))
    partial_by_n = {
        task[1]: transform_by_task[task] for task in partial_tasks
    }
    weighted_by_n = {
        task[1]: transform_by_task[task] for task in weighted_tasks
    }
    cumulative = np.empty(times.size, dtype=float)
    prior = 0.0

    for level in range(1, levels + 1):
        n = 2 ** (level - 1)
        lam = doubling["recursive_lambda"](level)
        aggregate = doubling["recursive_aggregator_variance"](level - 1)
        exact = n <= EXACT_COEFFICIENT_CUTOFF
        if exact:
            S, _, F, _, _ = doubling["counter_norms"](sqrt, n)
        else:
            S = partial_by_n[n - 1]
            F = weighted_by_n[n - 1]

        start = n
        stop = 2 * n - 1
        selected = (times >= start) & (times <= stop)
        if np.any(selected):
            q = times[selected] - start + 1
            if exact:
                beta = sqrt.beta(0, n)
                row_prefix = np.cumsum(beta * beta)
                partial = (
                    S * np.cumsum(row_prefix)[q - 1] / (1 - lam) +
                    aggregate * q)
            else:
                partial = np.asarray([
                    S * weighted_by_n[int(position) - 1] /
                    (1 - lam) + aggregate * position
                    for position in q
                ])
            cumulative[selected] = prior + k * k * partial

        prior += k * k * (S * F / (1 - lam) + n * aggregate)

    return np.sqrt(cumulative / times)


def chan_hybrid_curve(T, times, k, doubling, inverse_pool=None,
                      inverse_cache=None):
    """Cumulative RMSE for Chan et al.'s 50/50 hybrid mechanism.

    The aggregator uses independent noise and each bounded segment uses the
    square-root/``Opt`` factorization.  The original mechanism is a
    single-participation construction, so this comparison applies the usual
    conservative ``k**2`` group-privacy factor; ``b`` does not enter this
    curve.  Segment contributions are accumulated analytically, avoiding a
    dense ``O(T)`` variance schedule.
    """
    times = np.asarray(times, dtype=np.int64)
    if not times.size:
        return np.array([])
    if np.any(times < 1) or np.any(times > T):
        raise ValueError("times must lie in [1, T]")

    max_time = int(times.max())
    hybrid = seq.Hybrid(
        at=seq.Independent(),
        bounded=seq.Opt(N=mp.inf),
        w=0.5,
        init_chunk=2,
        ratio=2,
        exponential=False,
    )
    hybrid.grow(max_time)
    chunks = []
    start = 0
    for chunk in hybrid._subseqs:
        chunks.append((start, int(chunk)))
        start += int(chunk)
        if start >= max_time:
            break

    # Collect only the large prefix and weighted-prefix transforms.  Small
    # prefixes come from the shared square-root cache in doubling-trick.py.
    transform_tasks = []
    for start, chunk in chunks:
        if chunk > EXACT_COEFFICIENT_CUTOFF:
            transform_tasks.append(("partial", chunk - 1, 0, 0))
            transform_tasks.append(("weighted", chunk - 1, 0, 0))
        selected = (times > start) & (times <= start + chunk)
        for position in times[selected] - start:
            if position > EXACT_COEFFICIENT_CUTOFF:
                transform_tasks.append(("weighted", int(position) - 1, 0, 0))
    transform_values = _mixed_inverse_laplace(
        transform_tasks,
        inverse_pool=inverse_pool,
        result_cache=inverse_cache,
    )
    transform_by_task = dict(zip(transform_tasks, transform_values))
    _, _, squared_prefix, moment_prefix = \
        doubling["sqrt_cached_data"]()

    def square_sum(length):
        if length <= EXACT_COEFFICIENT_CUTOFF:
            return float(squared_prefix[length])
        return transform_by_task[("partial", length - 1, 0, 0)]

    def weighted_sum(length):
        if length <= EXACT_COEFFICIENT_CUTOFF:
            return float(length * squared_prefix[length] - moment_prefix[length])
        return transform_by_task[("weighted", length - 1, 0, 0)]

    cumulative = np.empty(times.size, dtype=float)
    prior = 0.0
    accumulated = 0.0
    for chunk_index, (start, chunk) in enumerate(chunks, start=1):
        bounded = hybrid._bounded_for_chunk(chunk)
        sensitivity_sq = float(bounded.sensitivity() ** 2)
        aggregator_variance = float(
            hybrid._at.variances_at([chunk_index])[0] / hybrid.w)
        combined = (2 * accumulated * aggregator_variance /
                    (math.sqrt(aggregator_variance) +
                     math.sqrt(accumulated)) ** 2)
        selected = (times > start) & (times <= start + chunk)
        if np.any(selected):
            q = times[selected] - start
            local_cumulative = np.asarray([
                weighted_sum(int(position)) for position in q
            ])
            cumulative[selected] = (
                prior + q * combined +
                sensitivity_sq * local_cumulative / (1 - hybrid.w))

        prior += (chunk * combined +
                  sensitivity_sq * weighted_sum(chunk) / (1 - hybrid.w))
        accumulated += (sensitivity_sq * square_sum(chunk) /
                        (1 - hybrid.w))

    return np.sqrt(k * k * cumulative / times)


def log_prefix_factor(n, s):
    """log((1/n) sum_{t=1}^n exp(2*t*s)) without overflow."""
    x = 2 * s
    return x + math.log(math.expm1(n * x)) - math.log(math.expm1(x)) - math.log(n)


def corrected_sensitivity_sq(gamma, delta, k, b, correction,
                             tail_cutoff=512):
    """Fourier sensitivity plus the exact finite monotonicity correction."""
    value = rs.multi_full_norm_sq(
        gamma,
        delta=delta,
        count=k,
        separation=b,
        tail_cutoff=tail_cutoff,
        method="fourier",
        backend="scipy",
    )
    coefficients, correction_prefix = correction
    return value + us.finite_correction_sq(
        coefficients, correction_prefix, count=k, separation=b)


def _monotone_start(coefficients):
    """Find the earliest trusted nonnegative, nonincreasing suffix."""
    for start in range(1, len(coefficients) - 1):
        tail = coefficients[start:]
        if np.all(tail >= 0) and np.all(tail[:-1] >= tail[1:]):
            return start
    raise ValueError(
        "coefficient prefix did not contain a numerically monotone suffix")


@lru_cache(maxsize=128)
def correction_data(delta, k, b):
    """Return base coefficients and the minimal monotonicity correction."""
    # Optimization visits many nearby delta values.  Keep these prefixes in
    # the local LRU cache rather than writing one sequence-cache file per
    # trial point.
    old_cache = sa.config["cache"]
    sa.config["cache"] = False
    try:
        prefix = sa.exact_convolution(
            CORRECTION_PREFIX, gamma=-0.5, alpha=-0.5, delta=float(delta))
        start = _monotone_start(prefix)
        correction = us.minimal_monotone_correction(prefix, start)
        required = correction.size + (int(k) - 1) * int(b)
        coefficients = sa.exact_convolution(
            required, gamma=-0.5, alpha=-0.5, delta=float(delta))
    finally:
        sa.config["cache"] = old_cache
    return coefficients, correction


def rmse_objective(parameters, n_hat, k, b, variant):
    if variant == "gamma-minus-1.5":
        gamma = -1.5
        delta, log_s = map(float, parameters)
    elif variant == "gamma-minus-0.5-corrected":
        gamma = -0.5
        delta, log_s = map(float, parameters)
    else:
        raise ValueError(f"unknown Toeplitz variant: {variant}")
    s = math.exp(log_s)
    delta_ok = ((-6 < delta < -0.5)
                if variant == "gamma-minus-0.5-corrected"
                else -8 < delta < 8)
    if not (delta_ok and -25 < log_s < -10):
        return 1e100
    try:
        correction = (correction_data(delta, k, b)
                      if variant == "gamma-minus-0.5-corrected" else None)
        if correction is None:
            right = rs.multi_full_norm_sq(
                gamma,
                delta=delta,
                count=k,
                separation=b,
                tail_cutoff=64,
                method="fourier",
                backend="scipy",
            )
        else:
            right = corrected_sensitivity_sq(
                gamma, delta, k, b, correction, tail_cutoff=64)
        if not mp.isfinite(right) or right <= 0:
            return 1e100
        left = rs.log_finite_upper_bound(
            n_hat, s, -gamma, delta=-delta) - 2 * n_hat * s
        left += log_prefix_factor(n_hat, s)
        return float(left + mp.log(right))
    except (ArithmeticError, ValueError, OverflowError):
        return 1e100


def optimize_toeplitz(T, k, b, variant, cache, cache_path,
                      no_cache=False, verbose=False):
    key = (variant, int(T), int(k), int(b))
    if not no_cache and key in cache:
        gamma, delta = cache[key]
        if verbose:
            print(f"Loaded {variant} Toeplitz parameters for k={k}, b={b}",
                  flush=True)
        return gamma, delta

    started = perf_counter()
    if variant == "gamma-minus-1.5":
        x0 = [2.0, -16.0]
        bounds = [(-8, 8), (-25, -10)]
    elif variant == "gamma-minus-0.5-corrected":
        x0 = [-1.5, -16.0]
        bounds = [(-6, -0.50001), (-25, -10)]
    else:
        raise ValueError(f"unknown Toeplitz variant: {variant}")
    result = minimize(
        rmse_objective,
        x0,
        args=(int(T), int(k), int(b), variant),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 100, "ftol": 1e-9, "gtol": 2e-5},
    )
    if not result.success and verbose:
        print(f"Warning: {variant} optimization did not report success for "
              f"k={k}, b={b}: "
              f"{result.message}", flush=True)
    if variant == "gamma-minus-1.5":
        gamma = -1.5
        delta = float(result.x[0])
    elif variant == "gamma-minus-0.5-corrected":
        gamma = -0.5
        delta = float(result.x[0])
    else:
        gamma, delta = map(float, result.x[:2])
    cache[key] = (gamma, delta)
    if not no_cache:
        write_cache(cache_path, cache)
    if verbose:
        print(f"Optimized {variant} k={k}, b={b}: gamma={gamma:.6f}, "
              f"delta={delta:.6f} ({perf_counter() - started:.2f}s)",
              flush=True)
    return gamma, delta


def toeplitz_curve(T, times, k, b, gamma, delta, verbose=False,
                   right_override=None, inverse_pool=None,
                   inverse_cache=None):
    """Realized cumulative RMSE without materializing beyond the cutoff."""
    started = perf_counter()
    times = np.asarray(times, dtype=np.int64)
    exact_times = times <= EXACT_COEFFICIENT_CUTOFF
    cumulative_energy = np.empty(times.size, dtype=float)
    if np.any(exact_times):
        strategy = seq.Anytime(-1 / 2, gamma, N=mp.inf,
                               delta=delta, tol=0)
        max_exact = int(times[exact_times][-1])
        left = strategy.first_k_left(max_exact)
        prefix_energy = np.cumsum(left * left)
        cumulative_energy[exact_times] = np.cumsum(prefix_energy)[
            times[exact_times] - 1]
    left_gamma = -gamma
    left_delta = -delta
    large_indices = np.flatnonzero(~exact_times)
    if large_indices.size:
        large_values = coefficient_weighted_sums(
            [int(times[index]) - 1 for index in large_indices],
            gamma=left_gamma, delta=left_delta,
            inverse_pool=inverse_pool, inverse_cache=inverse_cache)
        for index, value in zip(large_indices, large_values):
            cumulative_energy[index] = value

    if right_override is None:
        right = float(rs.multi_full_norm_sq(
            gamma,
            delta=delta,
            count=k,
            separation=b,
            tail_cutoff=512,
            method="fourier",
            backend="scipy",
        ))
    else:
        right = float(right_override)
    values = np.sqrt(right * cumulative_energy / times)
    if verbose:
        print(f"Computed Toeplitz RMSE curve for k={k}, b={b} "
              f"({perf_counter() - started:.2f}s)", flush=True)
    return values


def plot_results(times, results, output):
    dark2 = sns.color_palette("Dark2", 6)
    colors = {
        "doubling": dark2[0],
        "recursive": dark2[1],
        "chan-hybrid": dark2[4],
        "toeplitz-gamma-minus-1.5": dark2[2],
        "toeplitz-gamma-minus-0.5": dark2[3],
        "bounded": "black",
    }
    labels = {
        "doubling": "Doubling trick (calibrated)",
        "recursive": "Doubling trick (recursive)",
        "chan-hybrid": "Doubling trick (Chan et al.)",
        "toeplitz-gamma-minus-1.5": r"Toeplitz ($\gamma=-3/2$)",
        "toeplitz-gamma-minus-0.5": r"Toeplitz ($\gamma=-1/2$)",
        "bounded": "Square-root factorization",
    }

    fig, axes = plt.subplots(
        2, 3,
        sharex=True,
        sharey=True,
        figsize=(7.4, 5.0),
        layout="constrained",
    )
    for row, b in enumerate(B_VALUES):
        for col, k in enumerate(K_VALUES):
            ax = axes[row, col]
            result = results[(b, k)]
            for name in (
                "doubling", "recursive", "chan-hybrid",
                "toeplitz-gamma-minus-1.5",
                "toeplitz-gamma-minus-0.5", "bounded",
            ):
                series_times = result.get("times", {}).get(name, times)
                ax.plot(series_times, result[name], color=colors[name],
                        label=labels[name])
            ax.set_xscale("log", base=2)
            ax.set_yscale("log", base=2)
            ax.set_title(rf"$k={k},\ b={b}$", fontsize=9, loc="left")
            ax.grid(True, which="major", linewidth=0.5, alpha=0.45)
            ax.tick_params(labelsize=8)
            if row == 1:
                ax.set_xlabel("time", fontsize=9.5)
            if col == 0:
                ax.set_ylabel("RMSE", fontsize=9.5)

    axes[0, 0].set_xlim(1, int(np.max(times)))
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center",
               ncol=3, frameon=False, fontsize=9)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    main()
