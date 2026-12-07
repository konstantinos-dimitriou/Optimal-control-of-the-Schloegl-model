"""Optimal control: objective, optimization and gradient check."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import dolfinx_adjoint as dxa
import numpy as np
import pyadjoint
import ufl
from pyadjoint.optimization.optimization import SciPyConvergenceError

import time

#import cProfile, pstats

from src.config import Example, SolverConfig, TimeConfig
from src.solve_pde import PdeSetup, StateResult, build_setup, solve_state


# Helpers
def new_tape():
    """Fresh tape, annotation on. Call at the start of every optimization."""
    tape = pyadjoint.Tape()
    pyadjoint.set_working_tape(tape)
    pyadjoint.continue_annotation()
    return tape


def make_controls(setup: PdeSetup, init: Callable | float = 0.0) -> list:
    """N controls, one P1 function per time step. init: constant or callable (x, t) -> values."""
    controls = []
    for n in range(setup.num_steps):
        c = dxa.Function(setup.V, name=f"u_{n + 1}")
        if callable(init):
            t_n = setup.times[n + 1]
            c.interpolate(lambda x, t=t_n: init(x, t))
        else:
            c.x.array[:] = init
        controls.append(c)
    return controls


def _riesz_map(ex: Example) -> dict:
    return {"riesz_representation": ex.riesz}


# Objective functional
def build_objective(
        setup: PdeSetup,
        ex: Example,
        states: list,
        controls: list,
        ):
    """Scalar objective on the tape (see Example for the formula)."""
    dt, N, V = setup.dt, setup.num_steps, setup.V
    tracking = ex.tracking
    J = 0.0

    if tracking == "trajectory":
        n0 = int(round(ex.track_start_frac * N))
        if not 0 <= n0 < N:
            raise ValueError(f"track_start_frac={ex.track_start_frac} leaves no tracking window")
        
        #for n, y in enumerate(states):
        for n in range(n0, N + 1):
            y = states[n]
            d = dxa.Function(V, name=f"d_{n}")
            d.interpolate(lambda x, t=setup.times[n]: ex.desired(x, t))
            w = 0.5 if n in (0, N) else 1.0

            J += (0.5 * dt * w) * dxa.assemble_scalar(
                ufl.inner(y - d, y - d) * ufl.dx
            )
    elif tracking == "terminal":
        n = len(states) - 1
        y = states[n]
        d = dxa.Function(V, name="d_T")
        d.interpolate(lambda x, t=setup.times[n]: ex.desired(x, t))

        J += 0.5 * dxa.assemble_scalar(
            ufl.inner(y - d, y - d) * ufl.dx
        )
    else:
        raise ValueError(
            f"Unknown tracking mode {tracking!r}. "
            "Use 'terminal' or 'trajectory'."
        )

    for c in controls:
        if ex.kappa > 0: # L2 cost
            J = J + (0.5 * ex.kappa * dt) * dxa.assemble_scalar(ufl.inner(c, c) * ufl.dx)
        if ex.mu > 0: # L1 cost
            dxL = ufl.Measure("dx", metadata={"quadrature_rule": "vertex", "quadrature_degree": 1})   # nodal rule for the L1 term
            J = J + (0.5 * ex.mu * dt) * dxa.assemble_scalar(ufl.sqrt(c**2 + ex.eps) * dxL)
            #J = J + (0.5 * ex.mu * dt) * dxa.assemble_scalar(ufl.sqrt(c**2 + ex.eps) * ufl.dx)
    return J


# Optimization
@dataclass
class OptResult:
    setup: PdeSetup
    initial: StateResult      # state for zero control (dof arrays, snapshot)
    initial_controls: list    # zero controls (dof arrays, snapshot)
    optimal: StateResult      # state for optimal control
    controls: list            # optimal controls, N Functions (control n acts on (t_n, t_{n+1}])
    J_initial: float
    J_optimal: float
    converged: bool = True
    iterations: int = 0

"""
# Global iteration counter
iteration = 0

def callback(xk):
    global iteration
    iteration += 1
    print(f"\rCurrent iteration: {iteration}", end="", flush=True)
    #print(f"Current iteration: {iteration}", sep=' ', end='', flush=True)
    #print(item, sep=' ', end='', flush=True)
"""

def run_optimization(ex: Example) -> OptResult:
    new_tape()
    setup = build_setup(ex.pde)
    N = setup.num_steps
    controls = make_controls(setup, 0.0)

    # `forward` must stay referenced until the optimization is done (it owns the PDE problem).
    forward = solve_state(setup, ex.y0, controls, record_tape=True)

    # Snapshot the initial state/controls NOW: every tape replay during the optimization
    # overwrites the values of these very Function objects.
    initial = StateResult(forward.times, [s.x.array.copy() for s in forward.states])
    initial_controls = [c.x.array.copy() for c in controls]

    J = build_objective(setup, ex, forward.states, controls)
    J_initial = float(J)
    print(f"[{ex.name}] J(zero control) = {J_initial:.6e}")

    rf = pyadjoint.ReducedFunctional(J, [pyadjoint.Control(c, riesz_map=_riesz_map(ex)) for c in controls])

    #t0 = time.perf_counter(); rf(controls)
    #t1 = time.perf_counter(); rf.derivative()
    #t2 = time.perf_counter()
    #print(f"forward replay {t1 - t0:.1f}s, gradient {t2 - t1:.1f}s")
    
    # pyadjoint needs one bound entry per control (a bare (lb, ub) would only cover the first one)
    lb, ub = ex.bounds

    progress = {"it": 0, "x": None}   # last L-BFGS-B iterate, kept for the non-converged case
    def callback(xk):
        progress["it"] += 1
        progress["x"] = np.array(xk, copy=True)
        print(f"\rCurrent iteration: {progress['it']}", end="", flush=True)


    converged = True
    try:
        opt_controls = pyadjoint.minimize(
            rf,
            method="L-BFGS-B",
            bounds=([lb] * N, [ub] * N),
            tol=ex.tol,
            options=ex.opt_options,
            callback=callback,
        )
    except SciPyConvergenceError as err:
        converged = False
        print(f"\n[{ex.name}] WARNING: {err}\n  -> using the last iterate (iteration {progress['it']})")
        xk, n = progress["x"], len(controls[0].x.array)
        if xk is None or xk.size != N * n:
            raise  # nothing usable; the flat layout below only holds in serial
        opt_controls = []
        for k in range(N):
            c = dxa.Function(setup.V, name=f"u_{k + 1}")
            c.x.array[:] = xk[k * n:(k + 1) * n]
            opt_controls.append(c)


    #opt_controls = pyadjoint.minimize(
    #    rf,
    #    method="L-BFGS-B",
    #    bounds=([lb] * N, [ub] * N),
    #    tol=ex.tol,
    #    options=ex.opt_options,
    #    callback=callback
    #)

    optimal = solve_state(setup, ex.y0, opt_controls, record_tape=False)
    J_optimal = float(rf(opt_controls))
    print(f"[{ex.name}] J(optimal)     = {J_optimal:.6e}  (J(zero control) = {J_initial:.6e})")
    print(f"Number of iterations = {progress['it']}, converged = {converged}")
    return OptResult(setup, initial, initial_controls, optimal, list(opt_controls),
                     J_initial, J_optimal, converged, progress["it"])
    #print(f"[{ex.name}] J(optimal)     = {J_optimal:.6e}")
    #print(f"Number of iterations = {iteration}")
    #return OptResult(setup, initial, initial_controls, optimal, list(opt_controls), J_initial, J_optimal)


# MAKE THIS A TEST
# Gradient check
def taylor_check(ex: Example, num_steps: int = 10, seed: int = 0, h_scale: float=1e-2) -> float:
    """Taylor test of the reduced functional on a coarse, short version of the example.

    Expected convergence rate: ~2.0. Uses tight Newton tolerances because the test
    compares quantities of size 1e-6 ... 1e-10.
    """
    t = ex.pde.time
    spec = ex.pde.mesh_spec
    coarse_cells = (40,) if ex.pde.dim == 1 else (16, 16)
    pde = replace(
        ex.pde,
        time=TimeConfig(t.t_start, t.t_start + num_steps * t.dt, num_steps),
        mesh={"lower": spec["lower"], "upper": spec["upper"], "cells": coarse_cells},
        solver=SolverConfig(rtol=1e-12, atol=1e-12),
    )
    ex = replace(ex, pde=pde)

    new_tape()
    setup = build_setup(pde)

    # New
    #init = lambda x, tt: 0.5 + 0.1 * np.sin(0.3 * x[0]) * (1.0 + tt)   # u > 0 everywhere
    #controls = make_controls(setup, init)
    # Old
    controls = make_controls(setup, lambda x, tt: 0.1 * np.sin(0.3 * x[0]) * (1.0 + tt))
    
    
    forward = solve_state(setup, ex.y0, controls, record_tape=True)  # keep alive: owns the problem
    J = build_objective(setup, ex, forward.states, controls)
    print(f"[taylor] J(m) = {float(J):.12e}")
    Jhat = pyadjoint.ReducedFunctional(J, [pyadjoint.Control(c) for c in controls])

    print(f"h_scale: {h_scale}")

    rng = np.random.default_rng(seed)
    h = []
    for n in range(setup.num_steps):
        hn = dxa.Function(setup.V, name=f"h_{n + 1}")
        #hn.x.array[:] = rng.uniform(-1.0, 1.0, hn.x.array.shape)   # No scalling
        hn.x.array[:] = h_scale * rng.uniform(-1.0, 1.0, hn.x.array.shape)
        h.append(hn)

    # New
    #m = make_controls(setup, init)
    # Old
    m = make_controls(setup, lambda x, tt: 0.1 * np.sin(0.3 * x[0]) * (1.0 + tt))
    rate = pyadjoint.taylor_test(Jhat, m, h)
    print(f"[taylor] convergence rate (expect ~2.0): {rate:.3f}")
    return rate
