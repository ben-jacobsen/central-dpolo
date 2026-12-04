"""
    File: radial_sensitivity.py
    Author: Ben Jacobsen
    Purpose: implements methods for computing and bounding the
       finite-horizon sensitivity of Toeplitz factorizations
       in our family.
"""

import cmath
import math
from functools import cache, lru_cache

import mpmath as mp
import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.optimize import minimize, minimize_scalar


@lru_cache(maxsize=4096)
def _unit_circle(theta, precision):
    """Cache angular exponentials separately for each working precision.

    Called at the current mp.mp.prec, which must also be supplied as the key.
    The bounded cache is shared across radii and repeated partial sums.
    """
    return mp.exp(1j * theta)


def _sqrt_damped_norm_sq(complement):
    """Square-root factor norm, given the complementary parameter 1-r**2.

    Sum ((1/2)_n/n!)**2 r**(2n) = 2/pi * K(r**2), where K uses
    the parameter convention. Carlson's form avoids subtracting from one
    inside K when the supplied complement is tiny.
    """
    return 2 * mp.elliprf(0, complement, 1) / mp.pi


@cache
def full_norm_sq(gamma, alpha=-1 / 2, delta=0, tail_cutoff=2**10, prec=mp.mp.prec):
    """
    Compute the full, undamped squared l2 norm

        sum over n >= 0 ([z^n] f(z; gamma, delta))^2.

    This implementation is specialized to alpha = -1/2.  It uses the
    endpoint-stable Parseval calculation described in the paper appendix:

      1. integrate the smooth part corresponding to omega in [0, pi/3];
      2. on the singular part, set theta = exp(-s) and integrate up to
         s = tail_cutoff;
      3. replace the remaining tail by its leading asymptotic integral

             integral_S^infinity s^(2 gamma) log(s)^(2 delta) ds.

    The norm is finite exactly when

        gamma < -1/2,

    or when

        gamma = -1/2 and delta < -1/2.

    The tail approximation has relative correction O(tail_cutoff^-2)
    at the integrand level, so changing tail_cutoff is an easy numerical
    stability check.

    Returns mp.inf outside the square-integrable region.
    """
    gamma = mp.mpf(gamma)
    delta = mp.mpf(delta)
    alpha = mp.mpf(alpha)
    tail_cutoff = mp.mpf(tail_cutoff)

    if alpha != -mp.mpf("0.5"):
        raise NotImplementedError(
            "full_norm_sq currently implements the endpoint-stable "
            "formula only for alpha = -1/2")

    if gamma > -mp.mpf("0.5"):
        return mp.inf
    if gamma == -mp.mpf("0.5") and delta >= -mp.mpf("0.5"):
        return mp.inf
    if tail_cutoff <= -mp.log(mp.pi / 3):
        raise ValueError("tail_cutoff is too small")

    # Smooth part: omega in [0, pi/3].
    #
    # These are the I_1,...,I_4 quantities from the appendix.  atan2 is
    # used instead of atan(-omega/log(I1)) so that the endpoint omega=pi/3
    # is handled without division by zero.
    def smooth_integrand(omega):
        I1 = 2 * mp.cos(omega)
        I2 = mp.log(I1)**2 + omega**2
        I3 = mp.mpf("0.25") * mp.log(I2)**2
        I4 = mp.atan2(-omega, mp.log(I1)) + 2 * omega

        return (2 * I1**(-1) * I2**gamma * (I3 + I4**2)**delta)

    smooth = mp.quad(
        smooth_integrand,
        [0, mp.pi / 3],
    )

    # Singular part: theta in (0, pi/3], with theta = exp(-s).
    s0 = -mp.log(mp.pi / 3)

    def singular_integrand(s):
        theta = mp.exp(-s)
        lam = -mp.log(2 * mp.sin(theta / 2))
        omega = (mp.pi - theta) / 2
        L = lam**2 + omega**2

        angle = mp.atan2(omega, lam) - theta
        loglog_term = (mp.mpf("0.25") * mp.log(L)**2 + angle**2)

        return (theta / (2 * mp.sin(theta / 2)) * L**gamma *
                loglog_term**delta)

    # A few breakpoints keep the quadrature transparent and help mpmath
    # on large choices of tail_cutoff without changing the mathematics.
    points = [s0]
    point = mp.mpf(2)
    while point < tail_cutoff:
        if point > s0:
            points.append(point)
        point *= 2
    points.append(tail_cutoff)

    singular = mp.quad(singular_integrand, points)

    # Leading asymptotic tail:
    #
    #   integral_S^infinity s^(2 gamma) log(s)^(2 delta) ds.
    #
    # For gamma < -1/2, let rate = -(1 + 2 gamma) > 0 and substitute
    # u = log s.  For gamma = -1/2, integrate directly.
    if gamma < -mp.mpf("0.5"):
        rate = -(1 + 2 * gamma)
        shape = 1 + 2 * delta
        lower = rate * mp.log(tail_cutoff)

        tail = (mp.gammainc(shape, lower, mp.inf) / rate**shape)
    else:
        tail = (mp.log(tail_cutoff)**(1 + 2 * delta) / (-1 - 2 * delta))

    return mp.power(2, 2 * delta) / mp.pi * (smooth + singular + tail)


def _dirichlet_kernel_sq(angle, count):
    """Return ``|sum_{j=0}^{count-1} exp(2j*i*angle)|^2`` stably."""
    denominator = mp.sin(angle)
    if abs(denominator) < mp.mpf('1e-25'):
        return mp.mpf(count)**2
    return (mp.sin(count * angle) / denominator)**2


def multi_full_norm_sq(
    gamma,
    alpha=-1 / 2,
    delta=0,
    count=1,
    separation=1,
    tail_cutoff=2**10,
    method="direct",
    endpoint_cutoff=None,
    backend="scipy",
    flint_dps=50,
    gauss_order=16,
):
    """Compute the full squared sensitivity under b-min separation.

    ``count`` is the number of participating contributions and ``separation``
    is the minimum spacing ``b``.  The generating function is multiplied by

        P(z) = 1 + z**b + ... + z**((count - 1) * b).

    The endpoint tail uses ``count**2`` times the ordinary tail.  Indeed, after
    theta = exp(-s), the Dirichlet factor is

        |P(exp(i theta))|**2 = count**2 + O(count**2*b**2*exp(-2*s)).

    The smooth and transformed integrals retain the same endpoint-stable split
    as :func:`full_norm_sq`.  For very large ``count * separation``, callers
    can request the Fourier-resolved backend with ``method='fourier'``.
    The default direct method is intended for moderate participation counts.
    """
    if method == "fourier":
        return multi_full_norm_sq_fourier(
            gamma,
            alpha=alpha,
            delta=delta,
            count=count,
            separation=separation,
            tail_cutoff=tail_cutoff,
            endpoint_cutoff=endpoint_cutoff,
            backend=backend,
            flint_dps=flint_dps,
            gauss_order=gauss_order,
        )
    if method != "direct":
        raise ValueError("method must be 'direct' or 'fourier'")

    if int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    if int(separation) != separation or separation < 1:
        raise ValueError("separation must be a positive integer")
    count = int(count)
    separation = int(separation)

    gamma = mp.mpf(gamma)
    delta = mp.mpf(delta)
    alpha = mp.mpf(alpha)
    tail_cutoff = mp.mpf(tail_cutoff)
    if alpha != -mp.mpf('0.5'):
        raise NotImplementedError(
            "multi_full_norm_sq currently implements alpha = -1/2 only")
    if gamma > -mp.mpf('0.5'):
        return mp.inf
    if gamma == -mp.mpf('0.5') and delta >= -mp.mpf('0.5'):
        return mp.inf
    if tail_cutoff <= -mp.log(mp.pi / 3):
        raise ValueError("tail_cutoff is too small")

    def smooth_integrand(omega):
        I1 = 2 * mp.cos(omega)
        I2 = mp.log(I1)**2 + omega**2
        I3 = mp.mpf('0.25') * mp.log(I2)**2
        I4 = mp.atan2(-omega, mp.log(I1)) + 2 * omega
        base = 2 * I1**(-1) * I2**gamma * (I3 + I4**2)**delta
        angle = separation * (mp.pi / 2 - omega)
        return base * _dirichlet_kernel_sq(angle, count)

    def singular_integrand(s):
        theta = mp.exp(-s)
        lam = -mp.log(2 * mp.sin(theta / 2))
        omega = (mp.pi - theta) / 2
        L = lam**2 + omega**2
        angle = mp.atan2(omega, lam) - theta
        loglog_term = mp.mpf('0.25') * mp.log(L)**2 + angle**2
        base = (theta / (2 * mp.sin(theta / 2)) * L**gamma *
                loglog_term**delta)
        return base * _dirichlet_kernel_sq(separation * theta / 2, count)

    smooth = mp.quad(smooth_integrand, [0, mp.pi / 3])
    s0 = -mp.log(mp.pi / 3)
    points = [s0]
    point = mp.mpf(2)
    while point < tail_cutoff:
        if point > s0:
            points.append(point)
        point *= 2
    points.append(tail_cutoff)
    singular = mp.quad(singular_integrand, points)

    if gamma < -mp.mpf('0.5'):
        rate = -(1 + 2 * gamma)
        shape = 1 + 2 * delta
        lower = rate * mp.log(tail_cutoff)
        tail = mp.gammainc(shape, lower, mp.inf) / rate**shape
    else:
        tail = (mp.log(tail_cutoff)**(1 + 2 * delta) /
                (-1 - 2 * delta))

    return (mp.power(2, 2 * delta) / mp.pi *
            (smooth + singular + count**2 * tail))


def multi_full_norm_sq_fourier(
    gamma,
    alpha=-1 / 2,
    delta=0,
    count=1,
    separation=1,
    tail_cutoff=2**10,
    endpoint_cutoff=None,
    backend="scipy",
    flint_dps=50,
    gauss_order=16,
):
    """Fourier-resolved multi-participation norm.

    The direct implementation integrates the highly oscillatory factor

        |1 + z**b + ... + z**((k - 1) b)|**2

    as part of the full integrand.  For large ``count * separation`` this
    can miss the narrow peaks of the Dirichlet kernel.  Here we use

        Q(theta) = k + 2 sum((k-r) cos(r b theta))

    and write the norm as ``k**2 * full_norm + correction``.  The correction
    uses oscillatory quadrature on a smooth envelope.  Near the singular
    endpoint Q tends to k**2, so the ordinary endpoint-stable tail can be
    reused; ``endpoint_cutoff`` controls how far into that tail the explicit
    correction is integrated.

    The default ``backend='scipy'`` uses fast double-precision weighted
    quadrature.  ``backend='flint'`` uses arbitrary-precision Arb arithmetic
    and composite Gauss--Legendre quadrature for validation and high-accuracy
    calculations.
    The underlying endpoint-stable base norm is evaluated by
    :func:`full_norm_sq` at the active mpmath precision.
    """
    if backend == "flint":
        return multi_full_norm_sq_fourier_flint(
            gamma,
            alpha=alpha,
            delta=delta,
            count=count,
            separation=separation,
            tail_cutoff=tail_cutoff,
            endpoint_cutoff=endpoint_cutoff,
            flint_dps=flint_dps,
            gauss_order=gauss_order,
        )
    if backend != "scipy":
        raise ValueError("backend must be 'scipy' or 'flint'")

    if int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    if int(separation) != separation or separation < 1:
        raise ValueError("separation must be a positive integer")
    count = int(count)
    separation = int(separation)

    gamma = float(gamma)
    delta = float(delta)
    alpha = float(alpha)
    tail_cutoff = float(tail_cutoff)
    if alpha != -0.5:
        raise NotImplementedError(
            "multi_full_norm_sq_fourier currently implements alpha = -1/2 only")
    if gamma > -0.5 or (gamma == -0.5 and delta >= -0.5):
        return mp.inf
    s0 = -math.log(math.pi / 3)
    if tail_cutoff <= s0:
        raise ValueError("tail_cutoff is too small")

    if endpoint_cutoff is None:
        # Once count * separation * exp(-s) is small, Q differs from k**2
        # only by a rapidly decaying correction.  Leave a generous margin
        # beyond that transition while avoiding unnecessarily tiny doubles.
        endpoint_cutoff = max(16.0,
                              math.log(max(2, count * separation)) + 8.0)
        endpoint_cutoff = min(endpoint_cutoff, tail_cutoff)
    endpoint_cutoff = float(endpoint_cutoff)
    if endpoint_cutoff <= s0:
        raise ValueError("endpoint_cutoff is too small")

    theta_max = math.pi / 3
    theta_min = math.exp(-endpoint_cutoff)
    epsabs = 1e-11
    epsrel = 2e-9
    limit = 500

    def smooth_envelope(omega):
        I1 = 2 * math.cos(omega)
        I2 = math.log(I1) ** 2 + omega ** 2
        I3 = 0.25 * math.log(I2) ** 2
        I4 = math.atan2(-omega, math.log(I1)) + 2 * omega
        return 2 * I1 ** (-1) * I2 ** gamma * (I3 + I4 ** 2) ** delta

    def singular_envelope(theta):
        # The s-integrand from full_norm_sq, converted using ds = -dtheta/theta.
        theta = max(theta, 1e-300)
        lam = -math.log(2 * math.sin(theta / 2))
        omega = (math.pi - theta) / 2
        L = lam ** 2 + omega ** 2
        angle = math.atan2(omega, lam) - theta
        loglog_term = 0.25 * math.log(L) ** 2 + angle ** 2
        return (1 / (2 * math.sin(theta / 2)) * L ** gamma *
                loglog_term ** delta)

    def plain(func, lower, upper):
        return quad(func, lower, upper, epsabs=epsabs, epsrel=epsrel,
                    limit=limit)[0]

    smooth_mass = plain(smooth_envelope, 0, theta_max)
    singular_mass = plain(singular_envelope, theta_min, theta_max)

    # Q - k**2 = (k-k**2) + 2 sum_r (k-r) cos(r b theta).
    correction = (count - count ** 2) * (smooth_mass + singular_mass)
    for r in range(1, count):
        coefficient = 2 * (count - r)

        # In the smooth omega coordinate the phase is
        # cos(r*b*pi - 2*r*b*omega).
        frequency = 2 * r * separation
        phase = frequency * math.pi / 2
        smooth_cos = quad(
            smooth_envelope, 0, theta_max, weight="cos",
            wvar=frequency, epsabs=epsabs, epsrel=epsrel,
            limit=limit)[0]
        smooth_sin = quad(
            smooth_envelope, 0, theta_max, weight="sin",
            wvar=frequency, epsabs=epsabs, epsrel=epsrel,
            limit=limit)[0]
        correction += coefficient * (
            math.cos(phase) * smooth_cos + math.sin(phase) * smooth_sin)

        # In the singular theta coordinate the phase is simply r*b*theta.
        singular_cos = quad(
            singular_envelope, theta_min, theta_max, weight="cos",
            wvar=r * separation, epsabs=epsabs, epsrel=epsrel,
            limit=limit)[0]
        correction += coefficient * singular_cos

    base = full_norm_sq(
        gamma, alpha=alpha, delta=delta,
        tail_cutoff=tail_cutoff, prec=mp.mp.prec)
    if mp.isinf(base):
        return base
    prefactor = 2 ** (2 * delta) / math.pi
    return mp.mpf(count ** 2) * base + mp.mpf(prefactor * correction)


def multi_full_norm_sq_fourier_flint(
    gamma,
    alpha=-1 / 2,
    delta=0,
    count=1,
    separation=1,
    tail_cutoff=2**10,
    endpoint_cutoff=None,
    flint_dps=50,
    gauss_order=16,
):
    """Arbitrary-precision Fourier correction using python-flint.

    Unlike the SciPy backend, this path evaluates the oscillatory correction
    with Arb arithmetic.  Composite Gauss--Legendre quadrature uses cells no
    wider than half a period of the highest Fourier mode.  The participation
    factor is evaluated as a Dirichlet-kernel ratio inside each cell; Arb's
    interval arithmetic and a local series near its removable zeros avoid the
    cancellation that occurs in ordinary floating-point evaluation.

    This deliberately favors reliability over speed.  The number of cells is
    proportional to the largest oscillation frequency, so this backend is
    intended primarily for validation and high-accuracy calculations.
    """
    try:
        from flint import arb, ctx as flint_ctx
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "python-flint is required for backend='flint'") from exc

    if int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    if int(separation) != separation or separation < 1:
        raise ValueError("separation must be a positive integer")
    if int(gauss_order) != gauss_order or gauss_order < 2:
        raise ValueError("gauss_order must be an integer at least 2")
    count = int(count)
    separation = int(separation)

    gamma = float(gamma)
    delta = float(delta)
    alpha = float(alpha)
    tail_cutoff = float(tail_cutoff)
    if alpha != -0.5:
        raise NotImplementedError(
            "multi_full_norm_sq_fourier_flint currently implements "
            "alpha = -1/2 only")
    if gamma > -0.5 or (gamma == -0.5 and delta >= -0.5):
        return mp.inf
    s0 = -math.log(math.pi / 3)
    if tail_cutoff <= s0:
        raise ValueError("tail_cutoff is too small")

    if endpoint_cutoff is None:
        endpoint_cutoff = min(
            tail_cutoff,
            max(16.0, math.log(max(2, count * separation)) + 8.0),
        )
    endpoint_cutoff = float(endpoint_cutoff)
    if endpoint_cutoff <= s0:
        raise ValueError("endpoint_cutoff is too small")

    old_prec = flint_ctx.prec
    flint_ctx.dps = int(flint_dps)
    try:
        pi = arb.pi()
        zero = arb(0)
        half = arb("0.5")
        quarter = arb("0.25")
        gamma_arb = arb(str(gamma))
        delta_arb = arb(str(delta))
        theta_max = pi / 3
        theta_min = arb(str(math.exp(-endpoint_cutoff)))

        nodes = [arb.legendre_p_root(gauss_order, j, weight=True)
                 for j in range(gauss_order)]

        def envelope_smooth(omega):
            I1 = 2 * omega.cos()
            I2 = I1.log() ** 2 + omega ** 2
            I3 = quarter * I2.log() ** 2
            I4 = arb.atan2(-omega, I1.log()) + 2 * omega
            return 2 / I1 * I2 ** gamma_arb * (I3 + I4 ** 2) ** delta_arb

        def envelope_singular(theta):
            lam = -(2 * (theta / 2).sin()).log()
            omega = (pi - theta) / 2
            L = lam ** 2 + omega ** 2
            angle = arb.atan2(omega, lam) - theta
            loglog_term = quarter * L.log() ** 2 + angle ** 2
            return (1 / (2 * (theta / 2).sin()) * L ** gamma_arb *
                    loglog_term ** delta_arb)

        def kernel_correction(angle):
            # Q = (sin(k x) / sin(x))**2, with x understood modulo pi.
            # Reduce near removable zeros before taking the ratio.
            nearest = round(float(angle) / math.pi)
            local = angle - nearest * pi
            if abs(float(local)) < 1e-8:
                return (-arb(count * count * (count * count - 1)) /
                        3 * local ** 2)
            ratio = (count * local).sin() / local.sin()
            return ratio ** 2 - count * count

        def integrate(function, lower, upper, max_frequency):
            width = float(upper - lower)
            cells = max(1, int(math.ceil(max_frequency * width / math.pi)))
            lower = arb(lower)
            upper = arb(upper)
            step = (upper - lower) / cells
            total = zero
            for index in range(cells):
                left = lower + index * step
                right = left + step
                midpoint = (left + right) * half
                radius = (right - left) * half
                subtotal = zero
                for node, weight in nodes:
                    subtotal += weight * function(midpoint + radius * node)
                total += radius * subtotal
            return total

        smooth_correction = integrate(
            lambda omega: envelope_smooth(omega) *
            kernel_correction(separation * (pi / 2 - omega)),
            zero,
            theta_max,
            2 * (count - 1) * separation,
        )
        singular_correction = integrate(
            lambda theta: envelope_singular(theta) *
            kernel_correction(separation * theta / 2),
            theta_min,
            theta_max,
            (count - 1) * separation,
        )
        correction = smooth_correction + singular_correction

        base = full_norm_sq(
            gamma,
            alpha=alpha,
            delta=delta,
            tail_cutoff=tail_cutoff,
            prec=mp.mp.prec,
        )
        if mp.isinf(base):
            return base

        correction_text = correction.str(flint_dps, radius=False)
        correction_mp = mp.mpf(correction_text)
        prefactor = mp.power(2, 2 * delta) / mp.pi
        return mp.mpf(count * count) * base + prefactor * correction_mp
    finally:
        flint_ctx.prec = old_prec


def damped_norm_sq(r, gamma, alpha=-1 / 2, delta=0):
    """
    Compute the exponentially damped squared coefficient sum

        sum over n >= 0 r^(2n) ([z^n] f(z; gamma, delta))^2

    for 0 < r < 1.

    By Parseval, this equals

        (1 / 2pi) int_0^(2pi) |f(r exp(i theta))|^2 dtheta.

    Since the Taylor coefficients are real, the integrand is symmetric and
    we integrate over [0, pi].  The breakpoint at pi/3 is not mathematically
    necessary, but is useful numerically when r is close to 1.

    The square-root factor (alpha=-1/2, gamma=delta=0) uses a complete
    elliptic integral instead of quadrature. Other real exponents use real
    powers of moduli, with cached angular exponentials shared across radii.
    """
    r = mp.mpf(r)
    if not 0 < r < 1:
        raise ValueError("r must lie strictly between 0 and 1")

    alpha, gamma, delta = map(mp.mpf, (alpha, gamma, delta))
    if alpha == -mp.mpf('0.5') and gamma == 0 and delta == 0:
        return _sqrt_damped_norm_sq((1 - r) * (1 + r))
    # Match the generating function's limiting value at the origin.
    if r < mp.mpf('1e-20'):
        return mp.mpf(1)

    def integrand(theta):
        z = r * _unit_circle(theta, mp.mp.prec)
        one_minus_z = 1 - z
        value = mp.power(mp.fabs(one_minus_z), 2 * alpha)
        if gamma != 0 or delta != 0:
            A = -mp.log(one_minus_z) / z
            if gamma != 0:
                value *= mp.power(mp.fabs(A), 2 * gamma)
            if delta != 0:
                B = 2 * mp.log(A) / z
                value *= mp.power(mp.fabs(B), 2 * delta)
        return value

    return mp.quad(integrand, [0, mp.pi / 3, mp.pi]) / mp.pi


def multi_damped_norm_sq(
    r,
    gamma,
    alpha=-1 / 2,
    delta=0,
    count=1,
    separation=1,
):
    """Damped squared norm after multiplying by a participation polynomial.

    This is the transform needed for a finite-horizon radial upper bound:
    coefficients are damped by ``r**n``, so the participation polynomial is
    evaluated at ``r * exp(i*theta)`` rather than on the unit circle.
    """
    if int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    if int(separation) != separation or separation < 1:
        raise ValueError("separation must be a positive integer")
    count = int(count)
    separation = int(separation)
    if count == 1:
        return damped_norm_sq(r, gamma, alpha=alpha, delta=delta)

    r = mp.mpf(r)
    if not 0 < r < 1:
        raise ValueError("r must lie strictly between 0 and 1")
    alpha, gamma, delta = map(mp.mpf, (alpha, gamma, delta))
    if alpha != -mp.mpf('0.5'):
        raise NotImplementedError(
            "multi_damped_norm_sq currently implements alpha = -1/2 only")

    def integrand(theta):
        z = r * _unit_circle(theta, mp.mp.prec)
        one_minus_z = 1 - z
        value = mp.power(mp.fabs(one_minus_z), 2 * alpha)
        if gamma != 0 or delta != 0:
            A = -mp.log(one_minus_z) / z
            if gamma != 0:
                value *= mp.power(mp.fabs(A), 2 * gamma)
            if delta != 0:
                B = 2 * mp.log(A) / z
                value *= mp.power(mp.fabs(B), 2 * delta)
        participation = sum(z**(j * separation) for j in range(count))
        return value * abs(participation)**2

    return mp.quad(integrand, [0, mp.pi / 3, mp.pi]) / mp.pi


def finite_upper_bound(N, r, gamma, alpha=-1 / 2, delta=0):
    """
    Compute the radial upper bound

        sum over 0 <= n <= N a_n^2
            <= r^(-2N) sum over n >= 0 r^(2n) a_n^2.

    The returned value is the upper bound on the *squared* l2 norm.
    """
    if N < 0:
        raise ValueError("N must be nonnegative")

    r = mp.mpf(r)
    return mp.power(r, -2 * N) * damped_norm_sq(
        r, gamma, alpha=alpha, delta=delta)


def multi_finite_upper_bound(
    N,
    r,
    gamma,
    alpha=-1 / 2,
    delta=0,
    count=1,
    separation=1,
):
    """Radial finite-horizon upper bound with multi-participation."""
    if N < 0:
        raise ValueError("N must be nonnegative")
    r = mp.mpf(r)
    return mp.power(r, -2 * N) * multi_damped_norm_sq(
        r,
        gamma,
        alpha=alpha,
        delta=delta,
        count=count,
        separation=separation,
    )


@cache
def partial_sum(N, gamma, alpha=-1 / 2, delta=0, degree=None, prec=mp.mp.prec):
    """
    Numerically recover the inclusive finite squared coefficient sum

        sum over 0 <= n <= N ([z^n] f(z; gamma, delta))^2.

    Let

        Z(q) = sum_n a_n^2 exp(-q n)
             = damped_norm_sq(exp(-q/2), gamma, delta).

    Then Z(q)/q is the Laplace transform of the cumulative step function

        P(x) = sum_{n <= x} a_n^2.

    We numerically invert this transform with the Stehfest algorithm.

    The inversion is evaluated at x = N + 1/2 rather than x = N because P
    jumps at each integer.  Inverting exactly at an integer returns the
    midpoint across the jump, whereas N + 1/2 lies on the constant plateau
    whose value is the inclusive sum through N.

    If ``degree`` is omitted, mpmath selects the Stehfest degree from the
    active working precision. This is the recommended accuracy-oriented mode.
    Passing an even positive degree explicitly remains available for faster,
    reproducible exploratory calculations. For general exponents and very
    large N, forming r=exp(-q/2) at the inversion routine's internal
    precision can lose accuracy in 1-r; the square-root special case avoids
    forming r and its small gap entirely.
    """
    if N < 0:
        raise ValueError("N must be nonnegative")
    if degree is not None and (degree <= 0 or degree % 2):
        raise ValueError("Stehfest degree must be a positive even integer")

    x = mp.mpf(N) + mp.mpf("0.5")

    def transform(q):
        if alpha == -0.5 and gamma == 0 and delta == 0:
            return _sqrt_damped_norm_sq(-mp.expm1(-q)) / q
        r = mp.exp(-q / 2)
        return damped_norm_sq(r, gamma, alpha=alpha, delta=delta) / q

    kwargs = {"method": "stehfest"}
    if degree is not None:
        kwargs["degree"] = degree
    return mp.invertlaplace(transform, x, **kwargs)


@cache
def multi_partial_sum(
    N,
    gamma,
    alpha=-1 / 2,
    delta=0,
    count=1,
    separation=1,
    degree=None,
    prec=mp.mp.prec,
):
    """Recover a finite squared coefficient sum with participation shifts.

    If ``a_n`` are the coefficients of ``f`` and

        g(z) = f(z) (1 + z**separation + ... + z**((count - 1) * separation)),

    this returns ``sum_{n <= N} [z^n]g(z)^2``.  The damped norm of ``g`` is
    the Laplace transform needed by the same step-function inversion used in
    :func:`partial_sum`.  This avoids materializing the coefficient prefix,
    which is useful for finite-horizon square-root sensitivities at very large
    horizons.
    """
    if N < 0:
        raise ValueError("N must be nonnegative")
    if int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    if int(separation) != separation or separation < 1:
        raise ValueError("separation must be a positive integer")
    if degree is not None and (degree <= 0 or degree % 2):
        raise ValueError("Stehfest degree must be a positive even integer")

    count = int(count)
    separation = int(separation)
    x = mp.mpf(N) + mp.mpf("0.5")

    def transform(q):
        r = mp.exp(-q / 2)
        if count == 1 and alpha == -0.5 and gamma == 0 and delta == 0:
            numerator = _sqrt_damped_norm_sq(-mp.expm1(-q))
        else:
            numerator = multi_damped_norm_sq(
                r,
                gamma,
                alpha=alpha,
                delta=delta,
                count=count,
                separation=separation,
            )
        return numerator / q

    kwargs = {"method": "stehfest"}
    if degree is not None:
        kwargs["degree"] = degree
    return mp.invertlaplace(transform, x, **kwargs)


@cache
def weighted_partial_sum(N, gamma, alpha=-1 / 2, delta=0, degree=None,
                         prec=mp.mp.prec):
    """
    Recover the inclusive weighted squared coefficient sum

        sum over 0 <= n <= N (N + 1 - n) ([z^n] f(z; gamma, delta))^2.

    If ``a_n = [z^n] f`` and

        Z(q) = sum_n a_n^2 exp(-q n),

    then, writing ``A(z) = sum_n a_n^2 z^n``, the generating function of the
    weighted sums is

        sum_N W_N z^N = A(z) / (1 - z)^2.

    Converting the discrete step sequence to a Laplace transform therefore
    gives ``Z(q) / (q * (1 - exp(-q)))``.  As with ``partial_sum``, the
    inverse is evaluated at ``N + 1/2`` so that it lands on the plateau for
    the inclusive value through N.

    This quantity is useful for cumulative RMSE: if ``a_n`` are the left
    factor coefficients, then

        RMSE(T)^2 = sensitivity^2 * weighted_partial_sum(T - 1) / T.

    Equivalently, this is the sum of the inclusive partial sums through N;
    the direct inverse transform avoids performing one inversion per prefix.

    ``degree`` and ``prec`` have the same meaning as in ``partial_sum``.
    """
    if N < 0:
        raise ValueError("N must be nonnegative")
    if degree is not None and (degree <= 0 or degree % 2):
        raise ValueError("Stehfest degree must be a positive even integer")

    x = mp.mpf(N) + mp.mpf("0.5")

    def transform(q):
        denominator = q * (-mp.expm1(-q))
        if alpha == -0.5 and gamma == 0 and delta == 0:
            numerator = _sqrt_damped_norm_sq(-mp.expm1(-q))
        else:
            numerator = damped_norm_sq(
                mp.exp(-q / 2), gamma, alpha=alpha, delta=delta)
        return numerator / denominator

    kwargs = {"method": "stehfest"}
    if degree is not None:
        kwargs["degree"] = degree
    return mp.invertlaplace(transform, x, **kwargs)


def log_finite_upper_bound(N, s, gamma, alpha=-1 / 2, delta=0):
    """
    Compute the logarithm of the radial finite-horizon upper bound.

    Here s = -log(r), so

        U_N(s; gamma, delta)
          = exp(2 N s)
            * ||f(exp(-s) z; gamma, delta)||_2^2.

    Working with the logarithm avoids unnecessary overflow during
    optimization.
    """
    if N < 0:
        raise ValueError("N must be nonnegative")

    s = mp.mpf(s)
    if s <= 0:
        raise ValueError("s must be positive")

    r = mp.exp(-s)
    return (2 * N * s +
            mp.log(damped_norm_sq(r, gamma, alpha=alpha, delta=delta)))


def log_multi_finite_upper_bound(
    N,
    s,
    gamma,
    alpha=-1 / 2,
    delta=0,
    count=1,
    separation=1,
):
    """Logarithm of the multi-participation radial upper bound."""
    if N < 0:
        raise ValueError("N must be nonnegative")
    s = mp.mpf(s)
    if s <= 0:
        raise ValueError("s must be positive")
    return (2 * N * s + mp.log(multi_damped_norm_sq(
        mp.exp(-s),
        gamma,
        alpha=alpha,
        delta=delta,
        count=count,
        separation=separation,
    )))


def product_log_upper_bound(
    n_hat,
    N,
    s_L,
    s_R,
    gamma,
    alpha=-1 / 2,
    delta=0,
    tail_cutoff=100,
):
    """
    Logarithm of the product sensitivity bound.

    For finite N,

        log U_n_hat(s_L; -gamma, -delta)
        + log U_N(s_R; gamma, delta).

    For N = infinity,

        log U_n_hat(s_L; -gamma, -delta)
        + log ||f(gamma, delta)||_2^2,

    and s_R is ignored.
    """
    left = log_finite_upper_bound(
        n_hat,
        s_L,
        -gamma,
        alpha=alpha,
        delta=-delta,
    )

    if math.isinf(N):
        right = mp.log(
            full_norm_sq(
                gamma,
                alpha=alpha,
                delta=delta,
                tail_cutoff=tail_cutoff,
            ))
    else:
        right = log_finite_upper_bound(
            N,
            s_R,
            gamma,
            alpha=alpha,
            delta=delta,
        )

    return left + right


def damped_log_norm_moments(
    s,
    gamma,
    alpha=-1 / 2,
    delta=0,
    epsrel=1e-10,
):
    """
    Compute log Z and the first two moments of the exponent features.

    Let

        Z = ||f(exp(-s) z; gamma, delta)||_2^2,

        X(theta) = log |log(1/(1-z)) / z|,

        Y(theta) = log |(2/z) log(log(1/(1-z)) / z)|,

    with z = exp(-s + i theta).  Under the probability measure proportional
    to |f(z; gamma, delta)|^2 dtheta, this returns

        log Z,
        E[(X, Y)],
        Cov(X, Y).

    The six required integrals are evaluated together with scipy.quad_vec.
    This routine is intended for optimization, where ordinary double
    precision is sufficient; final reported sensitivities can still be
    recomputed with damped_norm_sq at arbitrary mpmath precision.
    """
    s = float(s)
    gamma = float(gamma)
    delta = float(delta)
    alpha = float(alpha)

    if s <= 0:
        raise ValueError("s must be positive")

    r = math.exp(-s)
    if r == 1.0:
        raise ValueError(
            "s is too small for the double-precision optimization routine")

    def integrand(theta):
        z = r * complex(math.cos(theta), math.sin(theta))
        one_minus_z = 1 - z
        L = -cmath.log(one_minus_z)
        A = L / z
        B = 2 * cmath.log(A) / z

        X = math.log(abs(A))
        Y = math.log(abs(B))

        log_weight = (2 * alpha * math.log(abs(one_minus_z)) + 2 * gamma * X +
                      2 * delta * Y)
        weight = math.exp(log_weight)

        return weight * np.array([
            1,
            X,
            Y,
            X * X,
            X * Y,
            Y * Y,
        ])

    values = (quad_vec(
        integrand,
        0,
        math.pi / 3,
        epsrel=epsrel,
        epsabs=1e-12,
    )[0] + quad_vec(
        integrand,
        math.pi / 3,
        math.pi,
        epsrel=epsrel,
        epsabs=1e-12,
    )[0]) / math.pi

    Z = values[0]
    mean = values[1:3] / Z

    second_moment = np.array([
        [values[3], values[4]],
        [values[4], values[5]],
    ]) / Z

    covariance = second_moment - np.outer(mean, mean)
    covariance = (covariance + covariance.T) / 2

    return math.log(Z), mean, covariance


def full_log_norm_moments(
    gamma,
    alpha=-1 / 2,
    delta=0,
    tail_cutoff=100,
    epsrel=1e-10,
):
    """
    Compute log Z and exponent-feature moments for the undamped norm.

    This is the optimization analogue of full_norm_sq.  It uses the same
    three-piece endpoint treatment:

      1. the smooth omega integral on [0, pi/3];
      2. theta = exp(-s) up to tail_cutoff;
      3. the leading asymptotic tail beyond tail_cutoff.

    It returns

        log Z,
        E[(X, Y)],
        Cov(X, Y),

    where

        X = log |log(1/(1-z)) / z|,
        Y = log |(2/z) log(log(1/(1-z)) / z)|.

    For Newton optimization we require gamma < -1/2 strictly.  At the
    boundary gamma=-1/2 the norm itself can be finite, but the gamma moments
    needed for derivatives need not be.
    """
    gamma = float(gamma)
    delta = float(delta)
    alpha = float(alpha)
    tail_cutoff = float(tail_cutoff)

    if alpha != -0.5:
        raise NotImplementedError(
            "full_log_norm_moments currently supports only alpha = -1/2")
    if gamma >= -0.5:
        raise ValueError("Newton optimization of the N=inf objective requires "
                         "gamma < -1/2 strictly")
    if tail_cutoff <= -math.log(math.pi / 3):
        raise ValueError("tail_cutoff is too small")

    log2 = math.log(2.0)

    def pack(weight, X, Y):
        return weight * np.array([
            1.0,
            X,
            Y,
            X * X,
            X * Y,
            Y * Y,
        ])

    # Smooth piece in the appendix's omega coordinate.
    def smooth_integrand(omega):
        I1 = 2 * math.cos(omega)
        log_I1 = math.log(I1)
        I2 = log_I1 * log_I1 + omega * omega
        I3 = 0.25 * math.log(I2)**2
        I4 = math.atan2(-omega, log_I1) + 2 * omega
        J = I3 + I4 * I4

        weight = 2 * I1**(-1) * I2**gamma * J**delta

        # |A|^2 = I2 and |B|^2 = 4 J.
        X = 0.5 * math.log(I2)
        Y = log2 + 0.5 * math.log(J)

        return pack(weight, X, Y)

    smooth = quad_vec(
        smooth_integrand,
        0,
        math.pi / 3,
        epsrel=epsrel,
        epsabs=1e-12,
    )[0]

    # Singular piece in theta=exp(-s).
    s0 = -math.log(math.pi / 3)

    def singular_integrand(s):
        theta = math.exp(-s)
        lam = -math.log(2 * math.sin(theta / 2))
        omega = (math.pi - theta) / 2
        L = lam * lam + omega * omega

        angle = math.atan2(omega, lam) - theta
        J = 0.25 * math.log(L)**2 + angle * angle

        weight = (theta / (2 * math.sin(theta / 2)) * L**gamma * J**delta)

        # Again |A|^2 = L and |B|^2 = 4 J.
        X = 0.5 * math.log(L)
        Y = log2 + 0.5 * math.log(J)

        return pack(weight, X, Y)

    singular = quad_vec(
        singular_integrand,
        s0,
        tail_cutoff,
        epsrel=epsrel,
        epsabs=1e-12,
    )[0]

    # Leading asymptotic tail.  Put u=log(s), so
    #
    #   s^(2 gamma) log(s)^(2 delta) ds
    #     = exp((2 gamma + 1)u) u^(2 delta) du.
    #
    # In the same approximation,
    #
    #   X ~ log(s) = u,
    #   Y ~ log(2) + log log(s) = log(2) + log(u).
    u0 = math.log(tail_cutoff)

    def tail_integrand(u):
        weight = math.exp((2 * gamma + 1) * u) * u**(2 * delta)
        X = u
        Y = log2 + math.log(u)
        return pack(weight, X, Y)

    tail = quad_vec(
        tail_integrand,
        u0,
        np.inf,
        epsrel=epsrel,
        epsabs=1e-12,
    )[0]

    values = smooth + singular + tail

    mass = values[0]
    mean = values[1:3] / mass

    second_moment = np.array([
        [values[3], values[4]],
        [values[4], values[5]],
    ]) / mass

    covariance = second_moment - np.outer(mean, mean)
    covariance = (covariance + covariance.T) / 2

    log_Z = 2 * delta * log2 - math.log(math.pi) + math.log(mass)

    return log_Z, mean, covariance


def _exponent_block_derivatives(
    n_hat,
    N,
    s_L,
    s_R,
    gamma,
    delta,
    alpha=-1 / 2,
    tail_cutoff=100,
):
    """
    Value, gradient, and Hessian of the fixed-radius exponent block.

    For finite N,

        J(p) = log U_n_hat(s_L; -p) + log U_N(s_R; p).

    For N = infinity,

        J(p) = log U_n_hat(s_L; -p) + log ||f_R(p)||_2^2,

    and there is no right damping parameter.

    In either case,

        grad J = 2 (E_R[(X,Y)] - E_L[(X,Y)]),

        Hess J = 4 (Cov_R(X,Y) + Cov_L(X,Y)).
    """
    log_Z_L, mean_L, covariance_L = damped_log_norm_moments(
        s_L,
        -gamma,
        alpha=alpha,
        delta=-delta,
    )

    if math.isinf(N):
        log_Z_R, mean_R, covariance_R = full_log_norm_moments(
            gamma,
            alpha=alpha,
            delta=delta,
            tail_cutoff=tail_cutoff,
        )
        value = (2 * n_hat * s_L + log_Z_L + log_Z_R)
    else:
        log_Z_R, mean_R, covariance_R = damped_log_norm_moments(
            s_R,
            gamma,
            alpha=alpha,
            delta=delta,
        )
        value = (2 * n_hat * s_L + log_Z_L + 2 * N * s_R + log_Z_R)

    gradient = 2 * (mean_R - mean_L)
    hessian = 4 * (covariance_R + covariance_L)

    return value, gradient, hessian


def _optimize_exponent_block(
    n_hat,
    N,
    s_L,
    s_R,
    gamma,
    delta,
    alpha,
    gamma_bounds,
    delta_bounds,
    tol,
    max_iter,
    tail_cutoff=100,
):
    """
    Damped Newton minimization of the convex (gamma, delta) block.
    """
    lower = np.array([
        float(gamma_bounds[0]),
        float(delta_bounds[0]),
    ])
    upper = np.array([
        float(gamma_bounds[1]),
        float(delta_bounds[1]),
    ])
    point = np.array([float(gamma), float(delta)])

    for _ in range(max_iter):
        value, gradient, hessian = _exponent_block_derivatives(
            n_hat,
            N,
            s_L,
            s_R,
            point[0],
            point[1],
            alpha=alpha,
            tail_cutoff=tail_cutoff,
        )

        if np.linalg.norm(gradient, ord=np.inf) <= tol:
            break

        # The Hessian is positive semidefinite.  pinv is a convenient,
        # transparent fallback for the nearly-collinear X,Y case.
        direction = -np.linalg.pinv(hessian) @ gradient

        # Numerical roundoff can occasionally spoil descent in a nearly
        # singular direction.  Fall back to steepest descent if necessary.
        if np.dot(gradient, direction) >= 0:
            direction = -gradient

        # Largest step that remains inside the box constraints.
        step = 1.0
        for i in range(2):
            if direction[i] > 0:
                step = min(
                    step,
                    0.99 * (upper[i] - point[i]) / direction[i],
                )
            elif direction[i] < 0:
                step = min(
                    step,
                    0.99 * (lower[i] - point[i]) / direction[i],
                )

        if step <= 0:
            break

        # Armijo backtracking.  A trial evaluation also computes moments,
        # but quad_vec evaluates all six moments in a single quadrature.
        directional_derivative = np.dot(gradient, direction)
        while step > 1e-8:
            trial = point + step * direction
            trial_value, _, _ = _exponent_block_derivatives(
                n_hat,
                N,
                s_L,
                s_R,
                trial[0],
                trial[1],
                alpha=alpha,
                tail_cutoff=tail_cutoff,
            )

            if trial_value <= (value + 1e-4 * step * directional_derivative):
                point = trial
                break

            step /= 2
        else:
            break

        if np.linalg.norm(step * direction, ord=np.inf) <= tol:
            break

    return float(point[0]), float(point[1])


def optimize_parameters(
    n_hat,
    N,
    gamma=-1 / 2,
    delta=0,
    s_L=None,
    s_R=None,
    alpha=-1 / 2,
    gamma_bounds=(-10, 5),
    delta_bounds=(-10, 10),
    log_s_bounds=(-40, 2),
    max_iter=20,
    tol=1e-6,
    scalar_tol=1e-5,
    exponent_tol=1e-7,
    exponent_max_iter=10,
    tail_cutoff=100,
    verbose=False,
):
    """
    Minimize the product radial bound by simple coordinate descent.

    For finite N the optimization variables are

        gamma, delta, s_L, s_R,

    with blocks s_L, s_R, and (gamma, delta).

    For N = infinity, the right factor is evaluated with full_norm_sq and
    there is no s_R block, leaving only s_L and (gamma, delta).

    Radius blocks are solved by bounded one-dimensional minimization.  The
    exponent block is solved jointly by damped Newton iterations using its
    analytic gradient and Hessian.

    The radius variables are optimized in log(s), since the useful scale of
    s can vary by many orders of magnitude when N is large.

    Parameters
    ----------
    n_hat:
        Finite horizon used for the left factor.
    N:
        Maximum horizon used for the right factor.
    gamma, delta:
        Initial exponents.
    s_L, s_R:
        Initial damping parameters.  For N=infinity, s_R is ignored and the
        returned value of s_R is None.  Otherwise both are reoptimized during
        each sweep.
    gamma_bounds, delta_bounds:
        Search intervals for the exponent coordinates.  If an optimum lands
        on a boundary, rerun with a wider interval.
    log_s_bounds:
        Search interval for log(s).  The default corresponds roughly to
        4e-18 <= s <= 7.4.
    max_iter:
        Maximum number of coordinate-descent sweeps.
    tol:
        Stop when the decrease in the log objective over a full sweep is at
        most this value.
    scalar_tol:
        Absolute tolerance passed to each bounded scalar minimization.
    exponent_tol:
        Infinity-norm stopping tolerance for the exponent gradient and step.
    exponent_max_iter:
        Maximum number of Newton iterations within each exponent block.
    tail_cutoff:
        Endpoint cutoff used by the undamped right norm when N=infinity.
    verbose:
        Print one line after each complete sweep.

    Returns
    -------
    dict
        Contains the optimized parameters, the final bound, convergence
        information, and the full iteration history.

    Notes
    -----
    For fixed gamma, delta the s_L and s_R subproblems are convex.  For
    fixed s_L, s_R the exponent block is jointly convex in gamma, delta, with
    gradient and Hessian given by feature means and covariances.
    """
    if n_hat < 0 or N < 0:
        raise ValueError("n_hat and N must be nonnegative")
    infinite_N = math.isinf(N)
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")
    if tol < 0 or scalar_tol <= 0 or exponent_tol <= 0:
        raise ValueError("invalid optimization tolerance")
    if exponent_max_iter <= 0:
        raise ValueError("exponent_max_iter must be positive")

    gamma_lo, gamma_hi = map(float, gamma_bounds)
    delta_lo, delta_hi = map(float, delta_bounds)
    log_s_lo, log_s_hi = map(float, log_s_bounds)

    if not gamma_lo < gamma_hi:
        raise ValueError("gamma_bounds must be increasing")
    if not delta_lo < delta_hi:
        raise ValueError("delta_bounds must be increasing")
    if not log_s_lo < log_s_hi:
        raise ValueError("log_s_bounds must be increasing")

    if infinite_N:
        # The full right norm requires gamma <= -1/2.  The Newton derivatives
        # require a strict interior point, so keep the optimization a tiny
        # distance inside the square-integrable region.
        gamma_hi = min(gamma_hi, -0.500001)
        if not gamma_lo < gamma_hi:
            raise ValueError(
                "for N=infinity, gamma_bounds must include values below -1/2")

    gamma = float(gamma)
    delta = float(delta)

    if infinite_N and gamma >= gamma_hi:
        gamma = min(-0.51, (gamma_lo + gamma_hi) / 2)

    if s_L is None:
        s_L = 1 / (2 * (n_hat + 1))
    s_L = float(s_L)

    if infinite_N:
        s_R = None
    else:
        if s_R is None:
            s_R = 1 / (2 * (N + 1))
        s_R = float(s_R)

    if s_L <= 0:
        raise ValueError("s_L must be positive")
    if not infinite_N and s_R <= 0:
        raise ValueError("s_R must be positive")

    def objective(s_left, s_right, g, d):
        return float(
            product_log_upper_bound(
                n_hat,
                N,
                s_left,
                s_right,
                g,
                alpha=alpha,
                delta=d,
                tail_cutoff=tail_cutoff,
            ))

    def optimize_s(cutoff, g, d):

        def objective_log_s(log_s):
            s = math.exp(log_s)
            return float(
                log_finite_upper_bound(
                    cutoff,
                    s,
                    g,
                    alpha=alpha,
                    delta=d,
                ))

        result = minimize_scalar(
            objective_log_s,
            bounds=(log_s_lo, log_s_hi),
            method="bounded",
            options={"xatol": scalar_tol},
        )
        return math.exp(result.x)

    history = []

    current = objective(s_L, s_R, gamma, delta)
    history.append({
        "iteration": 0,
        "gamma": gamma,
        "delta": delta,
        "s_L": s_L,
        "s_R": s_R,
        "log_bound": current,
    })

    converged = False

    for iteration in range(1, max_iter + 1):
        previous = current

        # Left radius: f_L = f(-gamma, -delta).
        s_L = optimize_s(
            n_hat,
            -gamma,
            -delta,
        )

        # Right radius exists only for finite N.
        if not infinite_N:
            s_R = optimize_s(
                N,
                gamma,
                delta,
            )

        # Exponent block: analytic damped Newton.
        gamma, delta = _optimize_exponent_block(
            n_hat,
            N,
            s_L,
            s_R,
            gamma,
            delta,
            alpha,
            (gamma_lo, gamma_hi),
            (delta_lo, delta_hi),
            exponent_tol,
            exponent_max_iter,
            tail_cutoff=tail_cutoff,
        )

        current = objective(s_L, s_R, gamma, delta)

        history.append({
            "iteration": iteration,
            "gamma": gamma,
            "delta": delta,
            "s_L": s_L,
            "s_R": s_R,
            "log_bound": current,
        })

        if verbose:
            if infinite_N:
                print(f"{iteration:2d}: "
                      f"gamma={gamma:.8g}, "
                      f"delta={delta:.8g}, "
                      f"s_L={s_L:.8g}, "
                      f"log_bound={current:.12g}")
            else:
                print(f"{iteration:2d}: "
                      f"gamma={gamma:.8g}, "
                      f"delta={delta:.8g}, "
                      f"s_L={s_L:.8g}, "
                      f"s_R={s_R:.8g}, "
                      f"log_bound={current:.12g}")

        improvement = previous - current
        if 0 <= improvement <= tol:
            converged = True
            break

    return {
        "gamma": gamma,
        "delta": delta,
        "s_L": s_L,
        "s_R": s_R,
        "r_L": mp.exp(-s_L),
        "r_R": None if infinite_N else mp.exp(-s_R),
        "log_bound": mp.mpf(current),
        "bound": mp.exp(current),
        "iterations": len(history) - 1,
        "converged": converged,
        "history": history,
    }
