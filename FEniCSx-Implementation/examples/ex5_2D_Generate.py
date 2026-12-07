"""2D Schloegl model: generate a wave front (thesis Example 5).

Domain [0,70]^2, T = 20, y2 = 0.25, y0 = 0. Desired state: the smooth stripe
70/3 <= x0 <= 140/3 (stationary), tracked on the second half of the time
interval [T/2, T] (trajectory tracking, trapezoid rule). L2 regularisation only.

Differences to thesis Example 5: the thesis tracks only the terminal state with
kappa = 1; here the state is tracked on [T/2, T] and kappa = 0.1.

Run from the project root:
    python -m examples.ex5_2D_Generate --taylor   # gradient check on a coarse mesh (do this first)
    python -m examples.ex5_2D_Generate --quick    # small/short version of the full run
    python -m examples.ex5_2D_Generate            # full run
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.config import Example, PdeConfig, ReactionConfig, TimeConfig
from src.control import run_optimization, taylor_check
from src.plotting import save_pvd


def y0(x):
    return np.zeros_like(x[0])  # start from the zero state


def desired(x, t):
    # smooth stripe, stationary (ignores t)
    return 0.5 * (np.tanh((x[0] - 70 / 3) / np.sqrt(2.0)) - np.tanh((x[0] - 140 / 3) / np.sqrt(2.0)))


ex = Example(
    name="ex5_2D_Generate",
    pde=PdeConfig(
        dim=2,  # mesh: MESHES[2], [0,70]^2 with 140 x 140 cells
        time=TimeConfig(t_start=0.0, t_end=20.0, num_steps=100),
        reaction=ReactionConfig(y1=0.0, y2=0.25, y3=1.0, m=1.0),
    ),
    y0=y0,
    desired=desired,
    kappa=0.1,
    mu=0.0,                    # no L1 term
    bounds=(-100.0, 100.0),
    opt_options={"gtol": 1e-3, "maxiter": 60},
    tracking="trajectory",
    track_start_frac=0.5,      # state tracked on [T/2, T]
)

if __name__ == "__main__":
    if "--taylor" in sys.argv:
        taylor_check(ex)
        sys.exit()

    if "--quick" in sys.argv:  # development version: coarser mesh, fewer steps, few iterations
        ex = replace(
            ex,
            name=ex.name + "_quick",
            pde=replace(
                ex.pde,
                mesh={"lower": (0.0, 0.0), "upper": (70.0, 70.0), "cells": (70, 70)},
                time=TimeConfig(t_start=0.0, t_end=20.0, num_steps=50),
            ),
            opt_options={"gtol": 1e-3, "maxiter": 10},
        )

    print("Running simulation")
    simulation_start_time = time.perf_counter()

    res = run_optimization(ex)
    out = Path("outputs") / f"out_{ex.name}"
    s = res.setup
    # The uncontrolled state is identically zero (y0 = 0, u = 0), so it is not exported.
    save_pvd(s, res.optimal.times, res.optimal.states, out / "state_optimal.pvd", name="y", stride=2)
    save_pvd(s, res.optimal.times[1:], res.controls, out / "control_optimal.pvd", name="u", stride=2)
    print(f"solve time: {time.perf_counter() - simulation_start_time:.1f} s")