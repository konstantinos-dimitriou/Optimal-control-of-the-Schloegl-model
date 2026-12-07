# FEniCSx + FEniCSx-Adjoint Implementation

This is a modernized and modular reimplementation of the original code using the FEniCSx and FEniCSx-Adjoint frameworks. The examples broadly follow the order of the original numerical experiments, with some adjustments to optimization tolerances and regularization parameters $\kappa$ and $\mu$ where necessary.

## Instructions

All commands should be executed from the `FEniCSx-Implementation/` directory.

### Running the examples

To run an example, run for instance:

```bash
python -m examples.ex1_1D_simple_tanh
```

Each example supports different control regularization strategies: L2, L1, and combined L2 + L1 costs. These can be selected by adjusting the `kappa` and `mu` parameters in the respective example configuration. Setting either parameter to zero disables the corresponding regularization term.

### Quick runs

The 2D examples are considerably more computationally expensive than their 1D counterparts. For an initial assessment, a quick run can be performed using a coarser mesh and fewer optimization iterations.

For example:

```bash
python -m examples.ex4_2D_Extinguish --quick
```

### Output

Results are saved in the `outputs/` directory. They include:

- **PVD files:** Simulation results that can be visualized using for instance ParaView.
- **PNG files:** For the 1D examples, visualizations of the uncontrolled and optimized states and corresponding controls.

## Tests

### Taylor tests

Each example supports a Taylor test to verify the correctness of the gradient computation for the objective functional. Run an individual test using:

```bash
python -m examples.<example-name> --Taylor
```
The expected convergence rate is approximately 2.0. The rates obtained for the current implementation are ex1: 1.997, ex2: 1.893, ex3: 1.893, ex4: 2.000, ex5: 2.000, ex6: 1.876.

### Unit tests

To run the remaining tests in the `tests/` directory:

```bash
pytest -v
```

## Requirements

The environment can be set up using either Conda or pip.

**Conda:**

```bash
conda env create -f environment.yml
conda activate fenicsx-adjoint-schloegl
```

**Pip:**

```bash
pip install -r requirements.txt
```

For reproducibility, the specified package versions should be respected. In particular, compatibility between FEniCSx, FEniCSx-Adjoint, and their dependencies is important.

## Future Work

The current implementation reproduces the main numerical experiments of the original work while providing a modular basis for further development.

Potential extensions include:

- **Purely time-dependent controls:** Investigating control strategies without spatial dependence.
- **Nonlocal feedback control:** Exploring feedback mechanisms.
- **Runtime optimization:** Improving computational efficiency, particularly for the more expensive 2D simulations.
- **Machine learning integration:** Combining the numerical solvers with the associated [neural network project](https://github.com/konstantinos-dimitriou/Neural-network-solvers-for-ODEs) to investigate neural-network-based approaches for solving PDEs.

