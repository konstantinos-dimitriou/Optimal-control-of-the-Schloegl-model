# Optimal Control of the Schlögl Model
## Overview

This repository provides Python implementations for the numerical simulation and optimal control of reaction-diffusion systems, with a particular focus on the **one- and two-dimensional Schlögl models**.

The main applications involve the manipulation of traveling wave fronts through optimal control, including **wave extinction, generation, and turning**. Different control strategies are investigated, including standard **L2 regularization** and sparse control approaches based on combined **L2 + L1 penalty functionals**.

The repository also provides implementations based on both the legacy FEniCS/FEniCS-Adjoint and the modern FEniCSx/FEniCSx-Adjoint frameworks, providing a basis for further numerical experiments and extensions.


## Theoretical Background

This code solves the optimal control problem
$$
\min_{u\in U_{ad}}J(y,u)=\int_0^T\int_\Omega|y-y_d|^2dxdt + \frac{\kappa}{2}\int_0^T\int_\Omega|u|^2dxdt + \frac{\mu}{2}\int_0^T\int_\Omega|u|dxdt
$$
subject to
$$
\begin{aligned}
\frac{\partial}{\partial t}y(x,t)-\Delta y(x,t) + R(y(x,t)) &= u(x,t),\quad\text{ in }\Omega\times(0,T),\\
\partial_\nu y(x,t) &= 0,\quad\quad\quad\text{ on }\partial\Omega\times(0,T),\\
y(x,0)&=y_0(x),\quad\,\,\,\text{ in }\Omega.\\
\end{aligned}
$$

The optimal control strategies and numerical approaches implemented in this repository are investigated in my Master's thesis. For a comprehensive list of cited papers, as well as in-depth theoretical and numerical analysis (including well-posedness, first order optimality conditions and sparsity results), please refer to the thesis:

> Konstantinos Dimitriou (2023). *On different control strategies for optimal control problems governed by prototypical reaction-diffusion equations.* University of Bonn.
>
> [**Read the full thesis on ResearchGate**](https://www.researchgate.net/publication/381887437_On_different_control_strategies_for_optimal_control_problems_governed_by_prototypical_reaction_diffusion_equations)

## Sample plots
### Extinguishing wave fonts in 1D
![](FEniCSx-Implementation/sample_plots/ex2_optimal.png)
### Generating wave fonts in 1D
![](FEniCSx-Implementation/sample_plots/ex3_optimal.png)
### Optimal state of a turning wave font in 2D
![](FEniCSx-Implementation/sample_plots/ex6_optimal_state.gif)
### Optimal control of a turning wave font in 2D
![](FEniCSx-Implementation/sample_plots/ex6_optimal_control.gif)


## Repository Structure

This repository contains two implementations of the optimal control problem described above. The first is the original implementation developed for my thesis, based on the legacy FEniCS and FEniCS-Adjoint frameworks. The second is a streamlined and modular reimplementation using the modern FEniCSx and FEniCSx-Adjoint frameworks.

The repository is organized as follows:

```
FEniCSx-Implementation/
├── examples/
│   ├── ex1_1D_simple_tanh.py
│   ├── ex2_1D_Extinguish.py
│   ├── ex3_1D_Generate.py
│   ├── ex4_2D_Extinguish.py
│   ├── ex5_2D_Generate.py
│   ├── ex6_2D_Turning.py
├── src/
│   ├── config.py
│   ├── control.py
│   ├── plotting.py
│   ├── solve_pde.py
├── tests/
│   ├── conftest.py
│   ├── test_control.py
│   ├── test_solve_pde.py
├── environment.yml
├── pyproject.toml
├── requirements.txt
│
Legacy-FEniCS-Implementation/
├── Schloegl_1D.py
├── Schloegl_2D.py
├── Optimal_control_Schloegl_1D.py
├── Extinguish_wave_fonts_2D.py
├── Generate_wave_fonts_2D.py
├── Turning_wave_fonts_2D.py
└── purely_time_dependent_controls.py
```


## Dependencies
For the exact dependecies also check out the coresponding subsection for each version.

### FEniCSx version:
- python[version='>=3.12']
- fenics-dolfinx=0.11
- dolfinx-adjoint
- scipy
- matplotlib
- pyvista
- ipykernel
- networkx
- pygraphviz
- pytest

### Legacy FEniCS version:
- Python 3
- FEniCS (version 2019.2.0 or compatible legacy version)
- FEniCS-Adjoint (version 2019.1.0)
- SciPy 

## License and Citation

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details. If you find this code or the associated numerical experiments useful for your work, please cite the Master's thesis:

> Konstantinos Dimitriou (2023). *On different control strategies for optimal control problems governed by prototypical reaction-diffusion equations.* University of Bonn.
>
> [**Read the full thesis on ResearchGate**](https://www.researchgate.net/publication/381887437_On_different_control_strategies_for_optimal_control_problems_governed_by_prototypical_reaction_diffusion_equations)
