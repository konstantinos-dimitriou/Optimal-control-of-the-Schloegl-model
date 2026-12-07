# Legacy FEniCS + FEniCS-Adjoint Implementation

> **Compatibility note:** This implementation uses the legacy FEniCS and FEniCS-Adjoint frameworks (Python 3) and is not compatible with the modern FEniCSx environment.
>
> For the updated and more modular implementation, see [`FEniCSx-Implementation/`](../FEniCSx-Implementation/).

## Dependencies

The following software is required:

- Python 3
- FEniCS 2019.2.0 (or a compatible legacy version)
- FEniCS-Adjoint 2019.1.0
- SciPy

Due to the age of the legacy frameworks, using a compatible preconfigured environment is recommended.

## Repository Structure

The codebase consists of 7 primary scripts. While there is some repetition between the optimal control files, they are separated by dimension and specific control objectives for clarity.

### PDE Solvers (Uncontrolled State)
* `Schloegl_1D.py`: Solves the baseline 1D Schlögl partial differential equation.
* `Schloegl_2D.py`: Solves the baseline 2D Schlögl partial differential equation.

### Optimal Control Scripts 1D
* `Optimal_control_Schloegl_1D.py`: Solves the optimal control problem in the 1-dimensional setting, allowing both L2 (standard) and L1 (sparse) penalty terms in the objective functional.
* `purely_time_dependent_controls.py`: Solves the optimal control problem utilizing **purely time-dependent controls**. *(Note: The theoretical foundation for this approach is studied in Section 2.7 of the thesis, though these specific numerical experiments were added subsequently).*

### Optimal Control Scripts 2D (Wave Front Manipulation)
These three scripts solve the optimal control problem in a 2-dimensional spatial domain, each targeting a specific wave front behavior:
* `Extinguish_wave_fonts_2D.py`: Applies control to stop/extinguish an expanding wave front.
* `Generate_wave_fonts_2D.py`: Applies control to an initial zero-state to generate a specific wave front pattern by the terminal time.
* `Turning_wave_fonts_2D.py`: Applies control to continuously turn an existing wave front in a counterclockwise direction while restraining its expansion.

## Instructions

To run the examples, navigate to the `Legacy-FEniCS-Implementation/` directory and execute the corresponding Python script. For example:

```bash
python Optimal_control_Schloegl_1D.py
```