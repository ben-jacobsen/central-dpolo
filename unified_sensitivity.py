"""Unified numerical sensitivity calculations.

This module combines the endpoint-stable radial calculation in
``radial_sensitivity`` with two finite modifications:

* ``count`` and ``separation`` describe the multi-participation polynomial
  ``1 + z**b + ... + z**((k-1)*b)``;
* a finite coefficient correction can majorize an eventually monotone
  sequence without changing its asymptotic tail.

The finite correction is evaluated algebraically, so it does not introduce a
second singular numerical integral.
"""

import argparse

import numpy as np

import radial_sensitivity as rs
import singular_approximation as sa


def replace_coefficient(coefficients, index, value):
    """Return a finite correction that replaces one coefficient by ``value``."""
    coefficients = np.asarray(coefficients, dtype=float)
    if index < 0 or index >= coefficients.size:
        raise ValueError("index must refer to a supplied coefficient")
    correction = np.zeros_like(coefficients)
    correction[index] = value - coefficients[index]
    return correction


def first_increase_correction(coefficients, index=1):
    """Majorize the first detected increase by replacing ``c_i`` with ``c_{i+1}``.

    This helper implements the common ``c_1' = c_2`` correction.  It returns
    an all-zero correction when the supplied prefix is already nonincreasing
    at the requested index.
    """
    coefficients = np.asarray(coefficients, dtype=float)
    if index < 0 or index + 1 >= coefficients.size:
        raise ValueError("index and index + 1 must be supplied coefficients")
    if coefficients[index + 1] <= coefficients[index]:
        return np.zeros_like(coefficients)
    return replace_coefficient(coefficients, index, coefficients[index + 1])


def minimal_monotone_correction(coefficients, monotone_start):
    """Return the pointwise-minimal correction to an eventually monotone prefix.

    ``monotone_start`` is the first index trusted to begin a nonnegative,
    nonincreasing tail.  The returned correction changes only indices below
    that point.  Working backwards, each corrected coefficient is the largest
    of zero, the original coefficient, and the corrected value to its right.
    This is the least sequence satisfying nonnegativity, monotonicity, and
    pointwise domination of the supplied prefix.
    """
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.ndim != 1:
        raise ValueError("coefficients must be one-dimensional")
    if (monotone_start < 0 or monotone_start >= coefficients.size):
        raise ValueError("monotone_start must be a supplied coefficient index")
    tail = coefficients[monotone_start:]
    if np.any(tail < 0) or np.any(tail[:-1] < tail[1:]):
        raise ValueError("supplied tail is not nonnegative and nonincreasing")

    corrected = coefficients.copy()
    running = max(0.0, corrected[monotone_start])
    for index in range(monotone_start - 1, -1, -1):
        running = max(0.0, running, corrected[index])
        corrected[index] = running
    return corrected - coefficients


def finite_correction_sq(
    coefficients,
    correction,
    count=1,
    separation=1,
):
    """Return the exact squared-norm change caused by a finite correction.

    ``coefficients`` must contain the base coefficients through the largest
    index needed by ``correction * P``.  If ``P`` is the multi-participation
    polynomial, the returned quantity is

        ||(f + q) P||_2^2 - ||f P||_2^2.
    """
    coefficients = np.asarray(coefficients, dtype=float)
    correction = np.asarray(correction, dtype=float)
    if coefficients.ndim != 1 or correction.ndim != 1:
        raise ValueError("coefficients and correction must be one-dimensional")
    if int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    if int(separation) != separation or separation < 1:
        raise ValueError("separation must be a positive integer")
    count = int(count)
    separation = int(separation)

    participation = np.zeros((count - 1) * separation + 1)
    participation[::separation] = 1
    corrected_participation = np.convolve(correction, participation)
    required = corrected_participation.size
    if coefficients.size < required:
        raise ValueError(
            f"need at least {required} base coefficients for this correction")

    base_participation = np.convolve(
        coefficients[:required], participation)[:required]
    cross = np.dot(base_participation, corrected_participation)
    correction_norm = np.dot(corrected_participation, corrected_participation)
    return 2 * cross + correction_norm


def damped_finite_correction_sq(
    coefficients,
    correction,
    radius,
    count=1,
    separation=1,
):
    """Damped version of :func:`finite_correction_sq`.

    This is the exact change in the damped squared norm at radius ``radius``.
    It is the correction needed inside a finite-horizon radial upper bound.
    """
    coefficients = np.asarray(coefficients, dtype=float)
    correction = np.asarray(correction, dtype=float)
    radius = float(radius)
    if not 0 < radius < 1:
        raise ValueError("radius must lie strictly between 0 and 1")
    count = int(count)
    separation = int(separation)
    participation = np.zeros((count - 1) * separation + 1)
    participation[::separation] = 1
    corrected_participation = np.convolve(correction, participation)
    required = corrected_participation.size
    if coefficients.size < required:
        raise ValueError(
            f"need at least {required} base coefficients for this correction")
    base_participation = np.convolve(
        coefficients[:required], participation)[:required]
    weights = radius ** np.arange(required)
    base_participation *= weights
    corrected_participation *= weights
    return (2 * np.dot(base_participation, corrected_participation) +
            np.dot(corrected_participation, corrected_participation))


def sensitivity_sq(
    gamma,
    alpha=-1 / 2,
    delta=0,
    count=1,
    separation=1,
    tail_cutoff=2**10,
    coefficients=None,
    correction=None,
):
    """Compute the corrected squared sensitivity or an upper bound thereof."""
    value = rs.multi_full_norm_sq(
        gamma,
        alpha=alpha,
        delta=delta,
        count=count,
        separation=separation,
        tail_cutoff=tail_cutoff,
    )
    if correction is None:
        return value
    if coefficients is None:
        raise ValueError("base coefficients are required with a correction")
    return value + finite_correction_sq(
        coefficients,
        correction,
        count=count,
        separation=separation,
    )


def log_variance_upper_bound(
    n_hat,
    N,
    s_L,
    s_R,
    gamma,
    alpha=-1 / 2,
    delta=0,
    count=1,
    separation=1,
    tail_cutoff=2**10,
    coefficients=None,
    correction=None,
):
    """Logarithm of the Laplace/radial variance upper bound.

    The left factor is unchanged by multi-participation.  The right factor
    uses ``multi_damped_norm_sq`` and therefore evaluates the participation
    polynomial at the damping radius.  A finite coefficient correction is
    added algebraically to the right damped norm.
    """
    left = rs.log_finite_upper_bound(
        n_hat, s_L, -gamma, alpha=alpha, delta=-delta)

    if np.isinf(N):
        right_norm = rs.multi_full_norm_sq(
            gamma,
            alpha=alpha,
            delta=delta,
            count=count,
            separation=separation,
            tail_cutoff=tail_cutoff,
        )
        if correction is not None:
            if coefficients is None:
                raise ValueError("base coefficients are required with a correction")
            right_norm += finite_correction_sq(
                coefficients, correction, count=count, separation=separation)
        right = np.log(float(right_norm))
    else:
        radius = np.exp(-float(s_R))
        right_norm = rs.multi_damped_norm_sq(
            radius,
            gamma,
            alpha=alpha,
            delta=delta,
            count=count,
            separation=separation,
        )
        if correction is not None:
            if coefficients is None:
                raise ValueError("base coefficients are required with a correction")
            right_norm += damped_finite_correction_sq(
                coefficients,
                correction,
                radius,
                count=count,
                separation=separation,
            )
        right = 2 * N * s_R + np.log(float(right_norm))
    return float(left) + float(right)


def main():
    parser = argparse.ArgumentParser(
        description="Compute endpoint-stable multi-participation sensitivity")
    parser.add_argument('--gamma', type=float, required=True)
    parser.add_argument('--delta', type=float, default=0)
    parser.add_argument('--alpha', type=float, default=-0.5)
    parser.add_argument('--count', type=int, default=1,
                        help='number of separated contributions')
    parser.add_argument('--separation', type=int, default=1,
                        help='minimum spacing b')
    parser.add_argument('--tail-cutoffs', type=int, nargs='+',
                        default=[8, 10], metavar='P',
                        help='evaluate at S=2**P')
    parser.add_argument('--majorize-first-increase', action='store_true',
                        help='replace c_1 by c_2 when c_2 > c_1')
    parser.add_argument('--monotone-start', type=int, metavar='INDEX',
                        help='first index of a trusted monotone tail')
    args = parser.parse_args()

    coefficients = correction = None
    if args.majorize_first_increase or args.monotone_start is not None:
        start = (1 if args.monotone_start is None else args.monotone_start)
        coefficient_count = start + 1 + (args.count - 1) * args.separation
        coefficients = sa.exact_convolution(
            coefficient_count, args.gamma, alpha=args.alpha, delta=args.delta)
        if args.monotone_start is None:
            correction = first_increase_correction(coefficients[:3])
        else:
            correction = minimal_monotone_correction(
                coefficients[:start + 1], start)
        print('prefix coefficients:', coefficients)
        print('prefix correction:', correction)

    for p in args.tail_cutoffs:
        value = sensitivity_sq(
            args.gamma,
            alpha=args.alpha,
            delta=args.delta,
            count=args.count,
            separation=args.separation,
            tail_cutoff=2**p,
            coefficients=coefficients,
            correction=correction,
        )
        print(f'S=2^{p}: squared sensitivity = {value}')


if __name__ == '__main__':
    main()
