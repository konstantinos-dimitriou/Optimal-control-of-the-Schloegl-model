import dolfinx_adjoint as dxa
import numpy as np
import ufl
from scipy.optimize import fsolve

from src.config import PdeConfig, ReactionConfig, SolverConfig, TimeConfig
from src.control import make_controls
from src.solve_pde import build_setup, solve_state

L, CELLS = 10.0, 200


def make_setup(reaction, t_end, num_steps):
    """1D problem on [0, L] with tight Newton tolerances."""
    pde = PdeConfig(
        dim=1,
        time=TimeConfig(0.0, t_end, num_steps),
        reaction=reaction,
        solver=SolverConfig(rtol=1e-12, atol=1e-12),
        mesh={"lower": (0.0,), "upper": (L,), "cells": (CELLS,)},
    )
    return build_setup(pde)


def scalar_reference(y0, u, dt, rc):
    """Implicit Euler for y' + R(y) = u with y constant in space: one scalar equation per step."""
    states = [y0]
    for u_n in u:
        y_prev = states[-1]

        def equation(y):
            return y - y_prev + dt * (rc.m * (y - rc.y1) * (y - rc.y2) * (y - rc.y3) - u_n)

        states.append(fsolve(equation, y_prev, xtol=1e-12)[0])
    return np.array(states)


def test_constant_state_matches_scalar_recurrence():
    """Without spatial variation the PDE reduces to one scalar equation per time step.

    The control changes from step to step, so this also checks the control
    indexing: controls[n] drives step n + 1 and is evaluated at times[n + 1].
    """
    rc = ReactionConfig(y1=0.0, y2=0.25, y3=1.0, m=1.0)
    setup = make_setup(rc, t_end=2.0, num_steps=20)

    controls = make_controls(setup, lambda x, t: 0.3 * np.sin(3.0 * t) + 0.0 * x[0])
    result = solve_state(setup, lambda x: 0.6 + 0.0 * x[0], controls)

    u = [0.3 * np.sin(3.0 * t) for t in setup.times[1:]]
    reference = scalar_reference(0.6, u, setup.dt, rc)

    for state, expected in zip(result.states, reference):
        np.testing.assert_allclose(state.x.array, expected, rtol=0, atol=1e-8)


def solve_heat():
    """Heat equation (no reaction, no control) with y0 = 1 + cos(k x), k = pi / L."""
    setup = make_setup(ReactionConfig(m=0.0), t_end=1.0, num_steps=20)
    k = np.pi / L
    result = solve_state(setup, lambda x: 1.0 + np.cos(k * x[0]))
    return setup, k, result


def test_heat_mode_decays_like_implicit_euler():
    """The cosine mode decays by 1 / (1 + dt k^2) per step, the constant part stays."""
    setup, k, result = solve_heat()
    x = setup.V.tabulate_dof_coordinates()[:, 0]

    for n, state in enumerate(result.states):
        expected = 1.0 + (1.0 + setup.dt * k**2) ** (-n) * np.cos(k * x)
        np.testing.assert_allclose(state.x.array, expected, rtol=0, atol=1e-4)


def test_mass_is_conserved_without_reaction():
    """With R = 0, u = 0 and Neumann conditions the integral of y does not change."""
    _, _, result = solve_heat()

    mass = [float(dxa.assemble_scalar(state * ufl.dx)) for state in result.states]

    np.testing.assert_allclose(mass, mass[0], rtol=1e-9)