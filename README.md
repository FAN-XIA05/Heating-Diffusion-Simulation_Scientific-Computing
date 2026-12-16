# Heating-Diffusion-Simulation_Scientific-Computing
This repository contains the C++ coursework and visualization files for a finite-difference study of heat diffusion. The project builds from simple cooling and one-dimensional examples to two- and three-dimensional heat equations, then compares Forward Euler with Backward Euler. A separate room-scale extension demonstrates anisotropic diffusion, equipment heat sources, window and door boundary conditions, and an air-conditioning sink.

## Project contents

### C++ programs

| File | Purpose |
|---|---|
| `Part1.cpp`, `pt1.1a.cpp` | Forward Euler for a scalar cooling equation and error norms against its exact solution. |
| `pt1.1b.cpp` | One-dimensional heat equation with a CSR finite-difference Laplacian. |
| `pt1.2a.cpp` | Assemble and display rows of a two-dimensional CSR Laplacian. |
| `pt1.2b.cpp` | Two-dimensional Forward Euler heat evolution and sensor interpolation. |
| `pt2.1.cpp` | Three-dimensional heat equation and a grid-refinement error comparison. |
| `pt2.2.cpp` | Three-dimensional sensor fitting, diffusivity bisection, and threshold-crossing calculation with Forward Euler. |
| `pt3.cpp` | Part III comparison: retain the Forward Euler baseline and use Backward Euler with Conjugate Gradients for the replacement method. |
| `room_extension.cpp` | Readable CSR implementation of the illustrative room-scale model. |
| `room_extension_opt.cpp` | Performance-oriented room-model implementation. It reuses one CSR matrix with a door-boundary diagonal patch; a `MATRIX_FREE` build applies the stencil without storing a matrix. Compile-time grid dimensions are available through `NXV`, `NYV`, and `NZV`. |
| `CSRMatrix.h` | Project CSR matrix class, including row assembly, matrix-vector products, scaling, and sorted-row addition. |

Each C++ file has its own `main()` and should be compiled as a separate program. Files without extensions in the directory are prebuilt executables for the current machine; rebuild from source for another operating system or processor.

### Reports and visualizations

- `Part III Report.md` — report on the assigned Forward/Backward Euler comparison and the room-scale extension.
- `Part III - Draft.md` — planning notes and draft material.
- `room_extension_3d_view_gif.py` — NumPy/Matplotlib renderer for the newer volumetric room animation. It also prints a comparison against reference values from `room_extension.cpp`.
- `render_room_extension.py` — creates `room_extension_diagram.png` and `room_extension_animation.gif`.
- `render_full_room.py` — creates an orthogonal-slice 3D animation and `full_room_slices_60s.png`.
- `room_visuals.py` — creates the unit-cube snapshot and multi-slice figures, plus `room_extension_demo.gif`.
- `numerical_visuals.py` — creates residual, cooling-curve, and CG-convergence figures.
- `heatingDiffusionGraph.py` — creates a unit-cube heat/cooling animation.
- `room_extension_visua.py` — an additional vectorized room visualization script; its output GIF is `room_extension_fast.gif`.

The newer 3D animation compares the open-door and closed-door room scenarios over time:

![3D room temperature evolution](room_extension_3d_view.gif)

The room animation shows cell-based rendering. The fixed colour scale is chosen to make room-scale variations visible, so the hottest rack cells can saturate the scale; read the temperature labels and color bar when interpreting the animation.

## Build and run

Use a C++17 compiler for the room extension and a C++20 compiler for programs that include `<numbers>` (including `pt3.cpp`). Build each program from the repository root so `CSRMatrix.h` is found.

### Part III comparison

```bash
g++ -std=c++20 -O2 -Wall -Wextra -pedantic pt3.cpp -o pt3
./pt3
```

This prints fitted diffusivities, sensor values, `Q(0)`, threshold-bracketing pairs, crossing times, and Backward Euler solver diagnostics.

### Room-scale simulation

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic room_extension.cpp -o room_extension
./room_extension
```

The optimized implementation can be built in either CSR or matrix-free mode:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic room_extension_opt.cpp -o room_extension_opt
./room_extension_opt

g++ -std=c++17 -O2 -Wall -Wextra -pedantic -DMATRIX_FREE room_extension_opt.cpp -o room_extension_opt_mf
./room_extension_opt_mf
```

### Python visualizations

Python 3 with NumPy, Matplotlib, and Pillow is required for the animation scripts. Install them if needed:

```bash
python3 -m pip install numpy matplotlib pillow
```

Generate the newer 3D GIF with:

```bash
python3 room_extension_3d_view_gif.py
```

The script writes `room_extension_3d_view.gif` beside itself. Other scripts can be run directly from the repository root to regenerate the outputs described above.

## Room model and interpretation

The illustrative room is 6 m × 4 m × 3 m, discretized into 30 × 20 × 15 cell-centred volumes. It starts at 22 °C with 35 °C outdoor air, uses directional effective diffusivities `(4e-4, 3e-4, 5e-4) m²/s`, and includes two rack heat sources, absorbed solar flux at the window, and Robin exchange at walls, window, and door. One scenario opens the door at 30 s; the comparison scenario keeps it closed. The AC is represented as a spatially uniform cooling sink controlled by the room-mean temperature.

Room dimensions, diffusivities, equipment heat fractions, heat-transfer coefficients, outdoor temperature, and AC settings are illustrative assumptions. The assignment provides no room measurements for calibration. The extension does not solve airflow, buoyancy, HVAC jets, or door-driven advection; use its outputs to demonstrate model behavior, not as validated predictions for an actual room.

In the room results, the mean is an average over all grid cells, the maximum is the hottest grid cell, and the door-sensor value is a local cell value. The nominal sensor coordinate is mapped to a cell centre by the current index rule, so it is a grid approximation to the stated location.

## Reproducibility notes

- The spatial matrix rows must be assembled in increasing column order for the CSR merge addition used by this project.
- Backward Euler is unconditionally stable for the linear diffusion step, but still needs an accurate sparse solve and a suitably small timestep for temporal accuracy.
- The room extension uses an explicit update and reports a timestep bound. Stability does not compensate for missing physics or uncalibrated inputs.
- Relative image paths in the report assume the report and its image/GIF assets remain together in the repository.

