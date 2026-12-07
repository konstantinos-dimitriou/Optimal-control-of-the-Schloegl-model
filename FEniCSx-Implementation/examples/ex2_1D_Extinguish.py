"""Thesis Example 1: 1D Schloegl model, desired state d = 0, L2 regularisation.

Run from the project root:
    python -m examples.ex1_1D_L2            # optimize + write results
    python -m examples.ex1_1D_L2 --taylor   # gradient check only
"""

import sys
from pathlib import Path

import numpy as np

from src.config import Example, PdeConfig, ReactionConfig, TimeConfig
from src.control import run_optimization, taylor_check
from src.plotting import plot_1d_state_control, save_pvd

import time


# Note that in the master thesis the example is different form the one presented in the paper
# See Example 1 in [Casas et al., 2013b] Casas, E., Ryll, C., and Tr¨oltzsch, F. (2013b). Sparse optimal control of the schl¨ogl
# and fitzhugh–nagumo systems. Computational Methods in Applied Mathematics, 13.
def y0_Casas_et_al(x):
    return (
        ((0 <= x[0]) & (x[0] <= 14))
        * (-1.0 * (1 - np.cos((x[0] - 7.0 + 1.0) * np.pi / 7)))

        + ((9 <= x[0]) & (x[0] <= 23))
        * (0.25 * (1 - np.cos((x[0] - 16.0 + 1.0) * np.pi / 7)))

        + ((17 <= x[0]) & (x[0] <= 31))
        * (-1.0 * 0.111111 * (1 - np.cos((x[0] - 24.0 + 1.0) * np.pi / 7)))

        + ((26 <= x[0]) & (x[0] <= 40))
        * (0.0625 * (1 - np.cos((x[0] - 33.0 + 1.0) * np.pi / 7)))
    )
def y0(x):
    return (
        ((0 <= x[0]) & (x[0] <= 14))
        * (-0.5 * (1 - np.cos(x[0] * np.pi / 7)))

        + ((9 <= x[0]) & (x[0] <= 23))
        * (0.125 * (1 - np.cos((x[0] - 9) * np.pi / 7)))

        + ((17 <= x[0]) & (x[0] <= 31))
        * (-0.5 * 0.111 * (1 - np.cos((x[0] - 17) * np.pi / 7)))

        + ((26 <= x[0]) & (x[0] <= 40))
        * (0.5 * 0.0625 * (1 - np.cos((x[0] - 26) * np.pi / 7)))
    )

def desired(x, t):
    return np.zeros_like(x[0])


ex = Example(
    name="ex2_1D_Extinguish",
    pde=PdeConfig(
        dim=1,
        time=TimeConfig(t_start=0.0, t_end=5.0, num_steps=100),
        reaction=ReactionConfig(y1=0.0, y2=-1.0, y3=1.0, m=0.33333)),
    y0=y0,
    desired=desired,
    kappa=0.5,
    mu=0.5,
    tol=1e-9,
    #eps=1e-8,
    opt_options= {"gtol": 1e-6, "maxiter": 500},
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
