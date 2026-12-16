# MATH2011 Scientific Computing Final Project

This repository contains the C++ coursework, final report, and visualizations for a finite-difference study of heat diffusion. The work progresses from scalar cooling and one-dimensional examples to two- and three-dimensional heat equations. Part III compares Forward Euler with Backward Euler on the assigned 3D problem; a separate room-scale model is included as an illustrative extension.

## Contents

### C++ source

| File | Purpose |
|---|---|
| `pt1.1a.cpp` | Forward Euler for scalar cooling and error norms against the exact solution. |
| `pt1.1b.cpp` | One-dimensional heat equation using a CSR finite-difference Laplacian. |
| `pt1.2a.cpp` | Assembly and inspection of a two-dimensional CSR Laplacian. |
| `pt1.2b.cpp` | Two-dimensional Forward Euler heat evolution and sensor interpolation. |
| `pt2.1.cpp` | Three-dimensional heat equation and grid-refinement error comparison. |
| `pt2.2.cpp` | 3D sensor fitting, diffusivity bisection, and threshold-crossing calculation with Forward Euler. |
| `pt3.cpp` | Part III Forward/Backward Euler comparison; Backward Euler uses Conjugate Gradients. |
| `room_extension.cpp` | Optional anisotropic room model with equipment, window, door, solar input, and Robin boundaries. |
| `CSRMatrix.h` | Project CSR sparse-matrix implementation used by the C++ programs. |

Each C++ file has its own `main()` and should be compiled separately. The room model is an optional extension; it is separate from the required controlled Part III comparison.

## Visualization scripts needed for the report

These are the Python scripts to keep when regenerating the figures used by the report, along with the new 3D room animation:

| Keep | Script | Main generated files |
|---|---|---|
| Yes | `numerical_visuals.py` | `residual_bisection_curves.png`, `cooling_curves_zoom.png`, `cg_residual_convergence.png` |
| Yes | `render_room_extension.py` | `room_extension_diagram.png`, `room_extension_animation.gif` |
| Yes | `render_full_room.py` | `room_extension_3d_animation.gif`, `full_room_slices_60s.png` |
| Yes | `room_extension_3d_view_gif.py` | `room_extension_3d_view.gif` |

The current Markdown report references five figure/animation assets; all five are already present in this submission folder. The additional `room_extension_3d_view.gif` is included and previewed below.

### New 3D room animation

`room_extension_3d_view.gif` compares the open-door and closed-door room scenarios over time. Its companion script reproduces the room model with NumPy and checks selected outputs against `room_extension.cpp`.

![3D room temperature evolution](room_extension_3d_view.gif)

## Build and run

Build from the repository root so the compiler can find `CSRMatrix.h`. Use an optimizing build for faster execution.

### Required Part III program

`pt3.cpp` uses `std::numbers`, so compile it with C++20:

```bash
g++ -std=c++20 -O2 -Wall -Wextra -pedantic pt3.cpp -o pt3
./pt3
```

The program reports fitted diffusivities, sensor values, `Q(0)`, threshold-bracketing pairs, crossing times, and Backward Euler solver diagnostics.

### Optional room model

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pedantic room_extension.cpp -o room_extension
./room_extension
```

### Python visualizations

The scripts require Python 3, NumPy, Matplotlib, and Pillow:

```bash
python3 -m pip install numpy matplotlib pillow
python3 numerical_visuals.py
python3 render_room_extension.py
python3 render_full_room.py
python3 room_extension_3d_view_gif.py
```

Each script writes its outputs to the repository directory. The report uses relative image paths, so keep its PNG/GIF assets beside `Part III Report.md`.

## Room model and limitations

The illustrative room is 6 m × 4 m × 3 m with a 30 × 20 × 15 cell-centred grid. It starts at 22 °C with 35 °C outdoor air, uses directional effective diffusivities `(4e-4, 3e-4, 5e-4) m²/s`, and includes two rack heat sources, absorbed solar flux at the window, and Robin exchange at walls, window, and door. One scenario opens the door at 30 s; the other keeps it closed. Air conditioning is represented as a spatially uniform cooling sink controlled by the room-mean temperature.

The assignment provides no room measurements for calibration. Room size, equipment heat loads, effective diffusivities, boundary coefficients, and HVAC settings are illustrative assumptions, not fitted or validated data. The room extension does not solve airflow, buoyancy, HVAC jets, or door-driven advection, so its outputs demonstrate model behavior rather than predict an actual facility.
