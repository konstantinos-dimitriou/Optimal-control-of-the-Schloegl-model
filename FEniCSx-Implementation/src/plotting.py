"""Output: consumes results only, never modifies them. States/controls may be Functions or arrays."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from dolfinx import fem, io

from src.solve_pde import PdeSetup


def _values(f):
    return f.x.array if hasattr(f, "x") else np.asarray(f)


def _ensure_parent(file_path):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)


def _surface(ax, setup, times, fields, title, cmap):
    x = setup.V.tabulate_dof_coordinates()[:, 0]
    order = np.argsort(x)  # dofs are not ordered in space
    Z = np.array([_values(f) for f in fields])[:, order]
    X, T = np.meshgrid(x[order], times)
    ax.plot_surface(X, T, Z, cmap=cmap, linewidth=0)
    ax.set(xlabel="x", ylabel="t", title=title)


def plot_1d(setup: PdeSetup, times, states, file_path):
    """3D surface plot y(x, t) for a 1D problem."""
    if setup.cfg.dim != 1:
        raise ValueError("plot_1d only works for dim = 1")
    fig = plt.figure()
    _surface(fig.add_subplot(projection="3d"), setup, times, states, "State", "plasma")
    _ensure_parent(file_path)
    fig.savefig(file_path, dpi=150)
    plt.close(fig)


def plot_1d_state_control(setup: PdeSetup, times, states, controls, file_path):
    """State (N+1 time levels) next to the control (N time levels, at t_1..t_N)."""
    if setup.cfg.dim != 1:
        raise ValueError("only for dim = 1")
    fig = plt.figure(figsize=(14, 6))
    _surface(fig.add_subplot(121, projection="3d"), setup, times, states, "State", "plasma")
    _surface(fig.add_subplot(122, projection="3d"), setup, times[1:], controls, "Control", "plasma")
    plt.tight_layout()
    _ensure_parent(file_path)
    fig.savefig(file_path, dpi=150)
    plt.close(fig)


def save_pvd(setup: PdeSetup, times, fields, file_path, name="y", stride=1):
    """Write fields (Functions or dof arrays) to .pvd, one .vtu per written step. 1D and 2D."""
    func = fem.Function(setup.V, name=name)
    _ensure_parent(file_path)
    with io.VTKFile(setup.msh.comm, file_path, "w") as vtk:
        for t_i, f_i in list(zip(times, fields))[::stride]:
            func.x.array[:] = _values(f_i)
            vtk.write_function(func, t_i)