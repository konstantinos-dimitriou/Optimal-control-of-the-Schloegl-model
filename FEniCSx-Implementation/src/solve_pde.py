"""Mesh / function space setup and forward solver for the Schloegl model (any dimension).

    y_t - Laplace(y) + R(y) = u   in Omega x (0, T),   d_nu y = 0,   y(0) = y0

Implicit Euler in time, P1 finite elements in space. Step n (n = 1,...,N) computes
y_n at t_n = t_start + n*dt and uses the control controls[n-1], i.e. the control
value on the interval (t_{n-1}, t_n]:

    (y_n - y_{n-1}, v) + dt [ (grad y_n, grad v) + (R(y_n), v) - (u_n, v) ] = 0

Tape recording (dolfinx-adjoint):
  record_tape=False (default): plain forward solve, nothing is recorded.
  record_tape=True: every assign / solve is recorded on the pyadjoint tape.
Importing dolfinx_adjoint switches annotation ON globally; record_tape=False switches it
off locally, so forward-only scripts need no special care.
"""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass

import dolfinx_adjoint as dxa
import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI
from pyadjoint.tape import stop_annotating

from src.config import PdeConfig, ReactionConfig


# Setup
@dataclass(frozen=True)
class PdeSetup:
    cfg: PdeConfig
    msh: mesh.Mesh
    V: fem.FunctionSpace  # P1 space for state and control

    @property
    def dt(self) -> float:
        return self.cfg.time.dt

    @property
    def num_steps(self) -> int:
        return self.cfg.time.num_steps

    @property
    def times(self) -> np.ndarray:
        """t_0, ..., t_N (integer based, no floating point accumulation)."""
        return self.cfg.time.t_start + self.dt * np.arange(self.num_steps + 1)


def create_mesh(cfg: PdeConfig, comm=MPI.COMM_WORLD) -> mesh.Mesh:
    spec = cfg.mesh_spec
    lower, upper, cells = spec["lower"], spec["upper"], spec["cells"]
    if cfg.dim == 1:
        return mesh.create_interval(comm, cells[0], [lower[0], upper[0]])
    if cfg.dim == 2:
        return mesh.create_rectangle(
            comm, [list(lower), list(upper)], list(cells), cell_type=mesh.CellType.triangle
        )
    raise NotImplementedError(f"dim = {cfg.dim}")


def build_setup(cfg: PdeConfig, comm=MPI.COMM_WORLD) -> PdeSetup:
    msh = create_mesh(cfg, comm)
    V = fem.functionspace(msh, ("Lagrange", 1))
    return PdeSetup(cfg=cfg, msh=msh, V=V)


# Solver
@dataclass
class StateResult:
    times: np.ndarray  # shape (N+1,)
    states: list       # N+1 dolfinx_adjoint.Function; states[n] = y at times[n]
    # Tape blocks only hold a weak reference to the problem. Keep the result (hence the
    # problem) alive for as long as the tape may be replayed, otherwise pyadjoint warns
    # and rebuilds the problem on every replay.
    problem: object = None


def reaction(y, rc: ReactionConfig):
    return rc.m*(y - rc.y1) * (y - rc.y2) * (y - rc.y3)


def solve_state(
    setup: PdeSetup,
    y0: Callable | fem.Function,
    controls: Sequence | None = None,
    *,
    record_tape: bool = False,
    ) -> StateResult:
    """Solve the state equation.

    controls: list of N dolfinx_adjoint.Function in setup.V (None = zero control).
    Every state is stored in its own Function (needed for the objective; the tape keeps
    these values anyway).
    """
    cfg, V, dt, N = setup.cfg, setup.V, setup.dt, setup.num_steps
    if controls is not None and len(controls) != N:
        raise ValueError(f"expected {N} controls, got {len(controls)}")

    ann = record_tape
    with nullcontext() if record_tape else stop_annotating():
        y = dxa.Function(V, name="y")            # unknown, also Newton initial guess
        y_prev = dxa.Function(V, name="y_prev")  # state at previous time step
        u = dxa.Function(V, name="u")            # control at current time step (zero if none)

        # Initial state: a constant, not a control, so it is deliberately not recorded.
        y_init = dxa.Function(V, name="y_0")
        if isinstance(y0, fem.Function):
            y_init.x.array[:] = y0.x.array
        else:
            y_init.interpolate(y0)
        states = [y_init]
        dxa.assign(y_init, y_prev, annotate=ann)
        dxa.assign(y_init, y, annotate=ann)  # warm start for the first Newton solve

        v = ufl.TestFunction(V)
        F = (
            (y - y_prev) * v
            + dt * (ufl.inner(ufl.grad(y), ufl.grad(v)) + reaction(y, cfg.reaction) * v - u * v)
        ) * ufl.dx

        problem = dxa.NonlinearProblem(
            F,
            y,
            bcs=[],  # pure Neumann: natural BC
            petsc_options=cfg.solver.petsc_options(),
            # The adjoint (transposed) linear solves are NOT covered by petsc_options.
            # Without this they fall back to loose iterative defaults -> inaccurate gradients.
            adjoint_petsc_options=cfg.solver.adjoint_petsc_options(),
            tlm_petsc_options=cfg.solver.adjoint_petsc_options(),
        )

        for n in range(N):
            if controls is not None:
                dxa.assign(controls[n], u, annotate=ann)
            problem.solve(annotate=ann)  # writes the result into y
            y_n = dxa.Function(V, name=f"y_{n + 1}")  # fresh function per step
            dxa.assign(y, y_n, annotate=ann)
            dxa.assign(y, y_prev, annotate=ann)
            states.append(y_n)

    return StateResult(times=setup.times, states=states, problem=problem)
