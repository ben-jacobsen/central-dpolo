import numpy as np
import mpmath as mp

import radial_sensitivity as rs
import singular_approximation as sa
import unified_sensitivity as us


def test_multi_count_one_matches_existing_full_norm():
    with mp.workdps(20):
        expected = rs.full_norm_sq(-0.51, delta=0.51, tail_cutoff=64)
        actual = us.sensitivity_sq(-0.51, delta=0.51, tail_cutoff=64)
    assert abs(actual - expected) < mp.mpf('1e-18')


def test_finite_prefix_correction_matches_direct_multi_norm_change():
    coefficients = sa.exact_convolution(100, -2.4, delta=1.75)
    correction = us.first_increase_correction(coefficients[:3])
    correction_full = np.zeros_like(coefficients)
    correction_full[:correction.size] = correction

    count, separation = 5, 4
    change = us.finite_correction_sq(
        coefficients, correction, count=count, separation=separation)

    participation = np.zeros((count - 1) * separation + 1)
    participation[::separation] = 1
    base = np.convolve(coefficients, participation)
    corrected = np.convolve(coefficients + correction_full, participation)
    expected = np.dot(corrected, corrected) - np.dot(base, base)
    assert np.isclose(change, expected)


def test_multi_sensitivity_cutoff_stabilizes():
    values = [float(us.sensitivity_sq(
        -0.51, delta=0.51, count=5, separation=4, tail_cutoff=2**p))
        for p in (4, 6, 8)]
    assert values[0] > values[1] > values[2]


def test_minimal_monotone_correction_is_pointwise_minimal():
    coefficients = np.array([1.0, 0.2, 0.35, 0.3, 0.25])
    correction = us.minimal_monotone_correction(coefficients, 2)
    np.testing.assert_allclose(
        coefficients + correction,
        [1.0, 0.35, 0.35, 0.3, 0.25],
    )


def test_multi_damped_bound_bounds_explicit_coefficients():
    gamma, delta = -3.0, 0.0
    count, separation, N = 3, 2, 128
    coefficients = sa.exact_convolution(N + 1, gamma, delta=delta)
    participation = np.zeros((count - 1) * separation + 1)
    participation[::separation] = 1
    expected = np.sum(np.convolve(coefficients, participation)[:N + 1]**2)
    bound = rs.multi_finite_upper_bound(
        N, np.exp(-1 / (N + 1)), gamma, delta=delta,
        count=count, separation=separation)
    assert float(bound) >= expected


def test_multi_variance_bound_reduces_to_existing_product_bound():
    arguments = dict(
        n_hat=32,
        N=128,
        s_L=0.02,
        s_R=0.01,
        gamma=-0.7,
        alpha=-0.5,
        delta=0.2,
    )
    expected = rs.product_log_upper_bound(**arguments)
    actual = us.log_variance_upper_bound(
        **arguments, count=1, separation=1)
    assert np.isclose(float(actual), float(expected), rtol=1e-12)
