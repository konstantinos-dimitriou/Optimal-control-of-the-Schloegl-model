"""Parameter containers. Pure numbers, strings and plain callables, no DOLFINx objects.

All containers are frozen dataclasses: create variations with
dataclasses.replace(cfg.time, num_steps=100) etc.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

# Mesh specification per spatial dimension.
#   lower / upper : corner coordinates of the (box-shaped) domain
#   cells         : number of cells in each coordinate direction
# 1D: interval, mesh size h = 0.1;  2D: square [0,70]^2 (thesis Example 4-6)
MESHES = {
    1: {"lower": (-25.0,), "upper": (25.0,), "cells": (500,)},
    #1: {"lower": (0.0,), "upper": (40.0,), "cells": (500,)},
    2: {"lower": (0.0, 0.0), "upper": (70.0, 70.0), "cells": (140, 140)},
}


@dataclass(frozen=True)
class TimeConfig:
    t_start: float = 0.0
    #t_end: float = 40.0
    t_end: float = 5.0
    #num_steps: int = 400
    num_steps: int = 100

    @property
    def dt(self) -> float:
        return (self.t_end - self.t_start) / self.num_steps


@dataclass(frozen=True)
class ReactionConfig:
    """R(y) = m(y - y1)(y - y2)(y - y3)"""
    #y1: float = 0.0
    #y2: float = 0.125
    #y3: float = 1.0
    y1: float = 0.0
    y2: float = -1.0
    y3: float = 1.0
    m: float = 1.0


@dataclass(frozen=True)
class SolverConfig:
    """Newton (PETSc SNES) + direct linear solver options."""

    rtol: float = 1e-10
    atol: float = 1e-10
    max_it: int = 50
    ksp_type: str = "preonly"
    pc_type: str = "lu"

    def petsc_options(self) -> dict:
        return {
            "snes_type": "newtonls",
            "snes_rtol": self.rtol,
            "snes_atol": self.atol,
            "snes_max_it": self.max_it,
            "snes_error_if_not_converged": True,
            "ksp_type": self.ksp_type,
            "pc_type": self.pc_type,
        }

    def adjoint_petsc_options(self) -> dict:
        """Linear solver for the adjoint / tangent-linear solves (direct, so gradients are accurate)."""
        return {"ksp_type": self.ksp_type, "pc_type": self.pc_type}


@dataclass(frozen=True)
class PdeConfig:
    dim: int
    time: TimeConfig = field(default_factory=TimeConfig)
    reaction: ReactionConfig = field(default_factory=ReactionConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    mesh: dict | None = None  # overrides MESHES[dim] if given

    def __post_init__(self):
        if self.dim not in MESHES:
            raise ValueError(f"dim must be one of {sorted(MESHES)}, got {self.dim}")

    @property
    def mesh_spec(self) -> dict:
        return self.mesh if self.mesh is not None else MESHES[self.dim]


@dataclass(frozen=True)
class Example:
    """Everything that differs between optimal control examples.

    Objective (u_n = control on (t_{n-1}, t_n], P1 in space, piecewise constant in time):

        J = 1/2 dt sum_{n=0}^{N} w_n |y_n - d(t_n)|^2          w_0 = w_N = 1/2, else 1
          + kappa/2 dt sum_{n=1}^{N} |u_n|^2_L2                  (L2 regularisation)
          + mu/2    dt sum_{n=1}^{N} int sqrt(u_n^2 + eps) dx    (smoothed L1 regularisation)

    A term is skipped when its weight is 0 (kappa=0 or mu=0).
    """

    name: str
    pde: PdeConfig
    y0: Callable                  # x -> values, x has shape (gdim, n_points)
    desired: Callable             # (x, t) -> values; a stationary d simply ignores t
    kappa: float = 1.0            # L2 weight
    mu: float = 1.0               # L1 weight
    eps: float = 1e-8             # smoothing of |u| ~ sqrt(u^2 + eps)
    bounds: tuple = (-100.0, 100.0)  # (lower, upper) box constraints on the control dofs
    tol: float = 1e-6             # passed to pyadjoint.minimize
    #opt_options: dict = field(default_factory=lambda: {"gtol": 1e-3, "maxiter": 500, "disp": True})
    opt_options: dict = field(default_factory=lambda: {"gtol": 1e-4, "maxiter": 500})
    riesz: str = "l2"             # gradient representation: "l2" (Euclidean) or "L2" (function space)
    tracking: str = "trajectory" # Either trajectory or terminal
    track_start_frac: float = 0.0   # trajectory tracking only: state tracked on [frac*T, T]
