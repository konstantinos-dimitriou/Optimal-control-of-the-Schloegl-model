"""2D Schloegl model: turn a wave front counterclockwise (thesis Example 6).

Domain [0,70]^2, T = 20, y2 = 0.25. Initial state: indicator of the band
|x0 - x1| <= 10. Desired state: the same band rotating over time (step function
around the line x0 = a(t) x1 + b(t)), tracked on the whole interval [0, T].
L2 + smoothed L1 regularisation (kappa = 0.1, mu = 1).

Run from the project root:
    python -m examples.ex6_2D_Turning --taylor   # gradient check on a coarse mesh (do this first)
    python -m examples.ex6_2D_Turning --quick    # small/short version of the full run
    python -m examples.ex6_2D_Turning            # full run
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.config import Example, PdeConfig, ReactionConfig, TimeConfig
from src.control import run_optimization, taylor_check
from src.plotting import save_pvd

T = 20.0  # final time; the rotation of the desired band is scaled by it (keep in sync with TimeConfig)


def desired(x, t):
    """Band of constant width 20 in x0-direction, rotating from x0 = x1 (t = 0) to x0 = 70 - x1 (t = T)."""
    a = (T - 2.0 * t) / T
    upper = a * x[1] + (10.0 * (T - t) + 80.0 * t) / T
    lower = a * x[1] + (-10.0 * (T - t) + 60.0 * t) / T
    return ((x[0] <= upper) & (x[0] >= lower)).astype(float)  # 0/1 values as float


def y0(x):
    # x0 <= x1 + 10 and x0 >= x1 - 10, i.e. exactly the desired band at t = 0
    return desired(x, 0.0)


ex = Example(
    name="ex6_2D_Turning",
    pde=PdeConfig(
        dim=2,  # mesh: MESHES[2], [0,70]^2 with 140 x 140 cells
        time=TimeConfig(t_start=0.0, t_end=T, num_steps=200),
        reaction=ReactionConfig(y1=0.0, y2=0.25, y3=1.0, m=1.0),
    ),
    y0=y0,
    desired=desired,
    #kappa=0.1,
    kappa=1.0,
    mu=1.0,
    #mu=0.0,
    #eps=1e-6,                  # smoothing of |u| ~ sqrt(u^2 + eps); open question, see notes
    bounds=(-100.0, 100.0),
    #opt_options={"gtol": 1e-3, "maxiter": 60},
    #opt_options={"gtol": 1e-3, "maxiter": 200},
    opt_options={"gtol": 1e-3, "maxiter": 400},
    tracking="trajectory",
    track_start_frac=0.0,      # state tracked on the whole interval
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
                time=TimeConfig(t_start=0.0, t_end=T, num_steps=100),  # keep t_end = T: the band rotates with T
            ),
            opt_options={"gtol": 1e-3, "maxiter": 10},
        )

    print("Running simulation")
    simulation_start_time = time.perf_counter()

    res = run_optimization(ex)
    out = Path("outputs") / f"out_{ex.name}"
    s = res.setup
    save_pvd(s, res.initial.times, res.initial.states, out / "state_uncontrolled.pvd", name="y", stride=4)
    save_pvd(s, res.optimal.times, res.optimal.states, out / "state_optimal.pvd", name="y", stride=4)
    save_pvd(s, res.optimal.times[1:], res.controls, out / "control_optimal.pvd", name="u", stride=4)
    print(f"solve time: {time.perf_counter() - simulation_start_time:.1f} s")