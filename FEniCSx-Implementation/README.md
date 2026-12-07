## FEniCSx + FEniCSx-Adjoint Implementation

This is a modern and updated implementation of the original legacy code. The examples follow rougly the order from the thesis, some minor adjustments may have been made to some tolerances and/or cost-terms kappa and mu.

## Instructions

Run from `FEniCSx-Implementation/` folder:
```bash
python -m examples.ex1_1D_simple_tanh
```

Each example can be adjusted to use either L2-, L1- or L2+L1- cost for the control.
To do this adjust the kappa and mu values in the example class, for L2 and L1 cost respectively.

For the 2D examples computation times are significantly longer than for the 1D examples.
For those one can do a first quick run on a coarser mesh with fewer maximal iterations, to see first results.
To do this run for example from `FEniCSx-Implementation/` folder:
```bash
python -m examples.ex4_2D_Extinguish --quick
```

Results will be saved to the `outputs/` folder. Both in .pvd-file format, which can for instance be visualized using ParaView,
and for the 1D examples as .png files for the uncontrolled and optimal states and cotrols.

## Tests

Taylor tests (i.e. checking if the compuation of the derivate of the objective functional is correct) can
be run for each example seperately by running the command
```bash
python -m examples.<example-name> --Taylor
```
(Rates (expect ~2.0): ex1: 1.997, ex2: 1.893, ex3: 1.893, ex4: 2.000, ex5: 2.000, ex6: 1.876)

For all the other tests in `tests/` folder run from the `FEniCSx-Implementation/` folder the command
```bash
pytest -v
```

## Requirements
Either use `environment.yml` with conda via
```bash
conda env create -f environment.yml
conda activate fenicsx-adjoint-schloegl
```
Or see `requirements.txt` and use
```bash
pip install -r requirements.txt
```

## Future work
Currently the results here are a recreation of the original results presented in the master thesis.
Future work in this repository might include:

- Purely time dependent cotrols.
- Nonlocal feedback control.
- Runtime optimization.

Possibly a combination with the machine learning project <project-link>, in order to solve PDEs with the use of neural networks.
