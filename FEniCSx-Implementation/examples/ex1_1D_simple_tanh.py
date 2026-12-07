"""Thesis Example 1: 1D Schloegl model, desired state d = 0, L2 regularisation.

Run from the project root:
    python -m examples.ex1_1D_L2            # optimize + write results
    python -m examples.ex1_1D_L2 --taylor   # gradient check only
"""

import sys
from pathlib import Path

import numpy as np

from src.config import Example, PdeConfig
from src.control import run_optimization, taylor_check
from src.plotting import plot_1d_state_control, save_pvd

import time


def y0(x):
    return 0.5 * (1.0 - np.tanh(x[0] / (2.0 * np.sqrt(2.0))))  # thesis (4.4)


def desired(x, t):
    return np.zeros_like(x[0])


ex = Example(
    name="ex1_1D_simple_tanh",
    pde=PdeConfig(dim=1),  # defaults: [-25, 25], 500 cells, T = 40, 400 steps, y2 = 0.125
    y0=y0,
    desired=desired,
    kappa=1.0,
    mu=0.0,  # no L1 term
    tracking="trajectory"
)

if __name__ == "__main__":
    if "--taylor" in sys.argv:
        taylor_check(ex)
    else:
        simulation_start_time = time.perf_counter()
        print("Running simulation")
        res = run_optimization(ex)
        out = Path("outputs", f"out_{ex.name}")
        s = res.setup
        plot_1d_state_control(s, res.optimal.times, res.optimal.states, res.controls, out / "optimal.png")
        plot_1d_state_control(s, res.initial.times, res.initial.states, res.initial_controls, out / "initial.png")
        save_pvd(s, res.optimal.times, res.optimal.states, out / "state.pvd", name="y", stride=4)
        save_pvd(s, res.optimal.times[1:], res.controls, out / "control.pvd", name="u", stride=4)
        print(f"solve time: {time.perf_counter() - simulation_start_time:.1f} s")
