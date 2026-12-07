"""2D Schloegl model: extinguish a wave front (legacy Extinguish_wave_fonts_2D.py).

Domain [0,70]^2 (141 x 141 vertices), T = 20, y2 = 0.25, initial state = smooth stripe
70/3 <= x1 <= 140/3, desired state d = 0 on the second half of the time interval,
L2 control regularisation only.

Run from the project root:
    python -m examples.ex_2D_extinguish --taylor   # gradient check on a coarse mesh (do this first)
    python -m examples.ex_2D_extinguish --quick    # small/short version of the full run
    python -m examples.ex_2D_extinguish            # full run
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

import time

from src.config import Example, PdeConfig, ReactionConfig, TimeConfig
from src.control import run_optimization, taylor_check
from src.plotting import save_pvd


def y0(x):
    return 0.5 * (np.tanh((x[0] - 70 / 3) / np.sqrt(2.0)) - np.tanh((x[0] - 140 / 3) / np.sqrt(2.0)))


def desired(x, t):
    return np.zeros_like(x[0])  # extinguish: no wave left


ex = Example(
    name="ex4_2D_Extinguish",
    pde=PdeConfig(
        dim=2,  # mesh: MESHES[2], [0,70]^2 with 140 x 140 cells
        time=TimeConfig(t_start=0.0, t_end=20.0, num_steps=100),
        reaction=ReactionConfig(y1=0.0, y2=0.25, y3=1.0, m=1.0),
    ),
    y0=y0,
    desired=desired,
    kappa=1.0,
    mu=0.0,                  # no L1 term
    #track_start_frac=0.5,    # state tracked on [T/2, T]
    bounds=(-100.0, 100.0),
    opt_options={"gtol": 1e-3, "maxiter": 200},
    tracking="terminal"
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
    save_pvd(s, res.initial.times, res.initial.states, out / "state_uncontrolled.pvd", name="y", stride=2)
    save_pvd(s, res.optimal.times, res.optimal.states, out / "state_optimal.pvd", name="y", stride=2)
    save_pvd(s, res.optimal.times[1:], res.controls, out / "control_optimal.pvd", name="u", stride=2)
    print(f"solve time: {time.perf_counter() - simulation_start_time:.1f} s")