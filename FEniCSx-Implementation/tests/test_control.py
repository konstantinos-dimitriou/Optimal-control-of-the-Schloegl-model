import dolfinx_adjoint as dxa
import numpy as np
import pytest

from src.config import Example, PdeConfig, ReactionConfig, TimeConfig
from src.control import build_objective, run_optimization, taylor_check
from src.solve_pde import build_setup


SLOPE = 0.5  # desired state d(x, t) = SLOPE * t


def make_example(**options):
    """Small 1D example; `options` are passed on to Example (kappa, mu, tracking, ...)."""
    pde = PdeConfig(
        dim=1,
        time=TimeConfig(0.0, 1.0, 10),
        reaction=ReactionConfig(y1=0.0, y2=0.125, y3=1.0),
        mesh={"lower": (-25.0,), "upper": (25.0,), "cells": (50,)},
    )
    return Example(
        name="test",
        pde=pde,
        y0=lambda x: 0.5 * (1.0 - np.tanh(x[0] / (2.0 * np.sqrt(2.0)))),
        desired=lambda x, t: SLOPE * t + 0.0 * x[0],
        **options,
    )


# Test 1: gradient from the adjoint against the objective
TAYLOR_CASES = {
    "l2_whole_interval": dict(mu=0.0),
    "l1_smoothed": dict(mu=1.0, eps=1e-6),
    "terminal": dict(mu=0.0, tracking="terminal"),
    "window": dict(mu=0.0, track_start_frac=0.5),
}


@pytest.mark.parametrize("options", list(TAYLOR_CASES.values()), ids=list(TAYLOR_CASES))
def test_taylor_convergence_rate(options):
    """The adjoint gradient must give second order convergence in the Taylor test.

    The smoothed L1 case fails (rate ~ 1) if the L1 term is not integrated with
    the same quadrature rule in the objective and in its derivative.
    """
    rate = taylor_check(make_example(**options))

    assert rate > 1.9


# Test 2: objective against a closed form
def constant_function(setup, value, name):
    f = dxa.Function(setup.V, name=name)
    f.x.array[:] = value
    return f


OBJECTIVE_CASES = {
    "whole_interval": dict(tracking="trajectory", track_start_frac=0.0, kappa=0.7, mu=1.3),
    "window": dict(tracking="trajectory", track_start_frac=0.5, kappa=0.7, mu=0.0),
    "terminal": dict(tracking="terminal", kappa=0.0, mu=1.3),
}


@pytest.mark.parametrize("options", list(OBJECTIVE_CASES.values()), ids=list(OBJECTIVE_CASES))
def test_objective_matches_closed_form(options):
    """For states, controls and d constant in space every integral is value * |Omega|."""
    ex = make_example(eps=1e-3, **options)
    setup = build_setup(ex.pde)
    N, dt = setup.num_steps, setup.dt
    spec = ex.pde.mesh_spec
    volume = spec["upper"][0] - spec["lower"][0]

    c = 1.0 + 0.1 * np.arange(N + 1)  # state y_n = c_n everywhere
    u = 0.1 * (np.arange(N) + 1.0)    # control u_n everywhere
    states = [constant_function(setup, c_n, f"y_{n}") for n, c_n in enumerate(c)]
    controls = [constant_function(setup, u_n, f"u_{n + 1}") for n, u_n in enumerate(u)]

    J = build_objective(setup, ex, states, controls)

    error = volume * (c - SLOPE * setup.times) ** 2  # int |y_n - d(t_n)|^2 dx
    if ex.tracking == "terminal":
        tracking = 0.5 * error[N]
    else:
        n0 = int(round(ex.track_start_frac * N))
        w = np.ones(N + 1)
        w[n0] = w[N] = 0.5  # trapezoid rule on the tracking window
        tracking = 0.5 * dt * np.sum(w[n0:] * error[n0:])
    l2 = 0.5 * ex.kappa * dt * np.sum(volume * u**2)
    l1 = 0.5 * ex.mu * dt * np.sum(volume * np.sqrt(u**2 + ex.eps))

    np.testing.assert_allclose(float(J), tracking + l2 + l1, rtol=1e-10)


# Test 3: optimization
def test_optimization_without_convergence_returns_last_iterate():
    """Reaching maxiter must not raise: we get the last iterate with a lower J."""
    ex = make_example(mu=0.0, tol=1e-14, opt_options={"gtol": 1e-12, "maxiter": 2})

    res = run_optimization(ex)

    assert not res.converged
    assert res.iterations == 2
    assert len(res.controls) == ex.pde.time.num_steps
    assert res.J_optimal < res.J_initial


def test_all_controls_respect_the_bounds():
    """The bounds must hold for the control of every time step, not only the first."""
    ex = make_example(mu=0.0, bounds=(-0.01, 0.01), tol=1e-14,
                      opt_options={"gtol": 1e-12, "maxiter": 5})

    res = run_optimization(ex)

    values = np.array([c.x.array for c in res.controls])
    assert np.max(np.abs(values)) <= 0.01 + 1e-12
    # The bound must be active, otherwise this test checks nothing.
    assert np.max(np.abs(values)) > 0.0099