"""Validation tests for the Fourier-resolved participation integral."""

import math

import mpmath as mp
import numpy as np
import pytest

import radial_sensitivity as rs
import singular_approximation as sa


def _kernel_direct(theta, count, separation):
    x = separation * theta / 2
    if abs(x) < 1e-12:
        return float(count * count)
    return float((mp.sin(count * x) / mp.sin(x)) ** 2)


def _kernel_fourier(theta, count, separation):
    return count + 2 * sum(
        (count - r) * math.cos(r * separation * theta)
        for r in range(1, count)
    )


def test_kernel_identity_and_moderate_norm():
    count, separation = 4, 3
    grid = np.linspace(1e-5, math.pi, 200)
    direct = np.array([
        _kernel_direct(theta, count, separation) for theta in grid
    ])
    fourier = np.array([
        _kernel_fourier(theta, count, separation) for theta in grid
    ])
    assert np.max(np.abs(direct - fourier)) < 1e-12

    reference = rs.multi_full_norm_sq(
        -1.2, delta=0.2, count=count, separation=separation,
        tail_cutoff=64, method="direct")
    actual = rs.multi_full_norm_sq(
        -1.2, delta=0.2, count=count, separation=separation,
        tail_cutoff=64, method="fourier")
    assert np.isclose(float(actual), float(reference), rtol=2e-7)


def test_fourier_norm_dominates_exact_finite_coefficient_prefix():
    count, separation = 3, 2
    prefix_length = 128
    coefficients = sa.exact_convolution(
        prefix_length, gamma=-2, alpha=-0.5, delta=0)
    expanded = np.zeros(prefix_length + (count - 1) * separation)
    for j in range(count):
        expanded[j * separation:j * separation + prefix_length] += coefficients
    prefix_norm = np.sum(expanded ** 2)

    actual = rs.multi_full_norm_sq(
        -2, delta=0, count=count, separation=separation,
        tail_cutoff=64, method="fourier")
    assert float(actual) >= prefix_norm * (1 - 1e-8)


def test_fourier_norm_matches_independent_high_precision_quadrature():
    # A more rapidly decaying endpoint makes the independent direct
    # quadrature reference reliable without importing the tail approximation
    # used by the implementation under test.
    gamma, delta = -2, 0
    count, separation = 4, 2
    with mp.workdps(50):
        def integrand(theta):
            z = mp.exp(1j * theta)
            f = sa.singular_function(z, gamma, -0.5, delta)
            p = sum(z ** (j * separation) for j in range(count))
            return abs(f * p) ** 2

        reference = mp.quad(
            integrand, [0, mp.pi / 3, mp.pi]) / mp.pi

    actual = rs.multi_full_norm_sq(
        gamma, delta=delta, count=count, separation=separation,
        tail_cutoff=512, method="fourier")
    assert np.isclose(float(actual), float(reference), rtol=2e-6)


def test_fourier_endpoint_cutoff_converges():
    values = [rs.multi_full_norm_sq(
        -2, delta=1, count=16, separation=10,
        tail_cutoff=128, endpoint_cutoff=cutoff, method="fourier")
        for cutoff in (16, 20, 24)]
    assert np.allclose(
        np.asarray([float(value) for value in values]),
        float(values[-1]),
        rtol=2e-7,
        atol=1e-9,
    )


def test_fourier_norm_is_stable_across_working_precisions():
    values = []
    for dps in (30, 50, 70):
        with mp.workdps(dps):
            values.append(float(rs.multi_full_norm_sq(
                -2, delta=1, count=16, separation=100,
                tail_cutoff=128, endpoint_cutoff=24, method="fourier")))
    assert np.allclose(values, values[-1], rtol=2e-7, atol=1e-9)
