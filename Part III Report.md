# Part III Report — Forward and Backward Euler for 3D Cooling Prediction

## Abstract

This investigation changes the time-integration stage of the Part II three-dimensional cooling calculation from Forward Euler to Backward Euler. The spatial grid, seven-point CSR Laplacian, initial temperature-above-ambient field, sensor locations and readings, diffusivity search interval, timestep, left-half average, and threshold-crossing procedure are held fixed. Backward Euler requires one sparse linear solve at each time step; because the project’s `CSRMatrix` provides storage and matrix–vector multiplication but no solver, a conjugate-gradient method is implemented in `pt3.cpp`. The fitted diffusivities and predicted threshold times differ slightly from the Forward Euler baseline. The report also discusses the well-posedness, anisotropic diffusion, boundary conditions, and room features that motivate a more realistic thermal model, while keeping those extensions separate from the assignment’s controlled numerical comparison.

## 1. Model and governing equations

### 1.1 Required Part II model

The program computes temperature above ambient, denoted by $u(x,y,z,t)$, on the unit cube

\[
\Omega=[0,1]^3,\qquad t\geq0.
\]

The governing equation is the constant-diffusivity heat equation

\[
u_t=\alpha\Delta u,
\qquad u|_{\partial\Omega}=0,
\]

where $\alpha>0$ is the diffusivity to be inferred separately for each experiment. The zero boundary value means that the boundary remains at ambient temperature; it is not a claim that an absolute temperature is zero.

The initial field is

\[
u(x,y,z,0)=
\left[\sin(\pi x)+0.3\sin(2\pi x)\right]
\sin(\pi y)\sin(\pi z).
\]

It vanishes on all six faces, so it is compatible with the homogeneous Dirichlet boundary condition. This prescribed smooth field is retained for both methods. For a physical room simulation, initial values would instead come from pre-operation measurements or a stated initial temperature profile; substituting such values here would change the assigned experiment.

The spatial mesh has $N=16$ subintervals in each direction, so $h=1/N=0.0625$, with $15^3=3375$ interior unknowns. The baseline timestep is

\[
\Delta t=\frac{h^2}{12}=0.000325520833333\ldots.
\]

### 1.2 Spatial discretisation and CSR assembly

For an interior grid point $(i,j,k)$, the discrete Laplacian is

\[
(L_hU)_{i,j,k}=\frac{
U_{i-1,j,k}+U_{i+1,j,k}+U_{i,j-1,k}+U_{i,j+1,k}+U_{i,j,k-1}+U_{i,j,k+1}-6U_{i,j,k}
}{h^2}.
\]

Boundary values are zero and are not stored as unknowns. The interior indices are flattened by

\[
\operatorname{index}(i,j,k)=((i-1)(N-1)+(j-1))(N-1)+(k-1).
\]

The code uses the project’s `CSRMatrix` to store ($L_h$). Each row contains at most seven values: the diagonal and the existing interior neighbours. Boundary neighbours are omitted from the unknown vector because their values are prescribed as zero. Entries are appended in increasing column-index order, followed by `end_row(row)`. This ordering is necessary for the CSR class’s merge-based addition and early-exit `get` operation. `matvec` then evaluates the discrete diffusion operator without storing the many zero entries of a dense matrix.

## 2. Parameters, observations, and derived quantities

The two experiments use the data from Part II Question 2:

| Case | Sensor location $(x_s,y_s,z_s)$| Observation time | Observed value $(u_{obs})$ | Threshold $(q_*)$ |
|---|---:|---:|---:|---:|
| 3D A | $(0.37,0.43,0.61)$ | (1/24) | 0.299423167500521 | 0.040 |
| 3D B | $(0.41,0.57,0.34)$ | (1/24) | 0.235155871713616 | 0.032 |

For each case and time integrator, the program defines the sensor residual

\[
R(\alpha)=S(\alpha)-u_{obs},
\]

where $S(\alpha)$ is the numerically predicted sensor value at $t=1/24$. The sensor lies between grid nodes, so $S$ is calculated using trilinear interpolation from the eight surrounding grid values. Bisection searches the fixed interval $[0.5,1.5]$ until its width is at most $10^{-7}$, yielding the estimated diffusivity $\hat\alpha$.

After fitting $\hat\alpha$, the code restarts the solution from the prescribed initial field and calculates the mean temperature above ambient over the left half of the cube,

\[
D=[0,1/2]\times[0,1]\times[0,1],\qquad
Q(t)=2\int_Du(\mathbf{x},t)\,d\mathbf{x}.
\]

The integral is approximated by the composite trapezoidal rule in each coordinate. The factor of two divides by the half-cube volume $1/2$, making $Q(t)$ an average. Endpoint half-weights are applied on each integration face, including the internal face $x=1/2$. The predicted cooling time $\hat t_*$ is the first threshold crossing, $Q(t)=q_*$. The first time step with $Q\le q_*$ and its preceding time step bracket the crossing; linear interpolation between those two values gives $\hat t_*$).

## 3. Numerical methods

### 3.1 Forward Euler baseline

The baseline method is explicit Forward Euler:

\[
\mathbf U^{n+1}=\mathbf U^n+\alpha\Delta tL_h\mathbf U^n.
\]

Every new grid value is computed from the complete old-time field. In the code, one CSR matrix–vector product forms $L_h\mathbf U^n$, followed by a vector update. This is inexpensive per step and reuses the existing implementation, but stability limits the timestep as the mesh is refined.

### 3.2 Backward Euler replacement

The Part III replacement uses Backward Euler for time integration while preserving all other choices:

\[
\mathbf U^{n+1}=\mathbf U^n+\alpha\Delta tL_h\mathbf U^{n+1},
\]

or equivalently

\[
(I-\alpha\Delta tL_h)\mathbf U^{n+1}=\mathbf U^n.
\]

The matrix ($A=I-\alpha\Delta tL_h$) is assembled in CSR by scaling the diffusion matrix, adding the identity, and using the CSR merge operation. The matrix is symmetric positive definite for this Dirichlet diffusion problem, so conjugate gradients (CG) is appropriate. The code uses the previous solution $\mathbf U^n$ as the initial guess for $\mathbf U^{n+1}$. It stops when the relative residual

\[
\frac{\|\mathbf b-A\mathbf x\|_2}{\|\mathbf b\|_2}\le10^{-12}
\]

or reports failure if it cannot converge within 200 iterations. In these runs, no solve exceeded three CG iterations. The printed maximum relative residual is below ($10^{-12}$), indicating that the linear-solver tolerance is being met.

Backward Euler is unconditionally stable for the linear diffusion equation, but this does not mean that arbitrarily large timesteps are accurate. It is first-order accurate in time and can damp transient modes more strongly than Forward Euler at the same timestep. Each step also costs more because it requires a linear solve rather than a single matrix–vector product. The assigned timestep is deliberately unchanged so the comparison isolates the time method.

## 4. Stability and well-posedness

### 4.1 Forward Euler von Neumann analysis

For the constant-coefficient, uniform-grid heat equation, consider a Fourier error mode

\[
e_{i,j,k}^n=G^n\exp\{\mathrm{i}(i\theta_x+j\theta_y+k\theta_z)\}.
\]

Substitution into Forward Euler gives the amplification factor

\[
G=1-4\alpha\Delta t\left[
\frac{\sin^2(\theta_x/2)}{h_x^2}+
\frac{\sin^2(\theta_y/2)}{h_y^2}+
\frac{\sin^2(\theta_z/2)}{h_z^2}
\right].
\]

Requiring ($|G|\le1$) for all wave numbers gives

\[
\Delta t\le\frac{1}{2\alpha(1/h_x^2+1/h_y^2+1/h_z^2)}.
\]

For equal spacing in three dimensions this is $\Delta t\le h^2/(6\alpha)$. With the project’s $\Delta t=h^2/12$, the baseline case $\alpha=1$ is at half the limiting timestep. The fitted values lie between about 0.89 and 1.05, also below the corresponding explicit stability limit. This Fourier argument assumes constant coefficients and a uniform grid; it is not a general proof for variable coefficients or irregular room geometries.

For Backward Euler, a diffusion eigenmode with eigenvalue $\lambda_h\le0$ is multiplied by

\[
G_{BE}=\frac{1}{1-\alpha\Delta t\lambda_h},
\]

so ($|G_{BE}|\le1$) for any positive timestep. Numerical stability does not by itself ensure accuracy; spatial and temporal resolution still matter.

### 4.2 Well-posedness

The modeled equation is a forward parabolic initial-boundary-value problem. For $\alpha>0$, a sufficiently regular initial field, and specified compatible boundary data, the heat equation has a unique solution that depends continuously on its data. In this code the initial sine field is zero on the boundary, consistent with the homogeneous Dirichlet condition. This boundary condition also removes the constant-temperature ambiguity that can arise with pure Neumann conditions. If all boundaries were insulated, a transient solution would retain its initial mean; a steady Poisson problem with pure Neumann data would additionally require net-source/flux compatibility and a reference mean to determine a unique solution.

## 5. Results and comparison

The program’s results are summarized below. Values are printed to 12 significant digits; small differences in the last digits can arise from floating-point arithmetic.

| Case | Method | $N$  | $\Delta t$ | $\hat\alpha$ | Sensor at fitted $\hat\alpha$ | $Q(0)$ | $\hat t_*$ |
|---|---|---:|---:|---:|---:|---:|---:|
| 3D A | Forward Euler | 16 | 0.000325520833333 | 0.893761783838 | 0.299423164202 | 0.331447792288 | 0.0716574880950 |
| 3D A | Backward Euler | 16 | 0.000325520833333 | 0.902557820082 | 0.299423177562 | 0.331447792288 | 0.0716245982504 |
| 3D B | Forward Euler | 16 | 0.000325520833333 | 1.03879478574 | 0.235155870671 | 0.331447792288 | 0.0685790046982 |
| 3D B | Backward Euler | 16 | 0.000325520833333 | 1.05014899373 | 0.235155875097 | 0.331447792288 | 0.0685680311955 |

![residual_bisection_curves](residual_bisection_curves.png)

Both methods fit the sensor readings closely. The Backward Euler fitted diffusivity is higher by approximately 0.00880 in Case A and 0.01135 in Case B. This shift is expected in a parameter-fitting comparison: the time discretisation changes the predicted sensor value for a fixed diffusivity, so bisection adjusts $\hat\alpha$ to match the same observed reading. The resulting $\hat\alpha$ values should therefore be interpreted together with their time integrator.

![cooling_curves](cooling_curves_zoom.png)
The predicted cooling times differ by approximately $3.29 \times 10^{-5}$ time units in Case A and $1.10 \times10^{-5}$ in Case B, with Backward Euler predicting a slightly earlier crossing in both cases. These differences are small relative to the reported crossing times and the timestep, but they are consistent with the accumulated effect of changing the time update and refitting diffusivity. The solution is recalculated from the same initial field for the cooling prediction, as required.

The program prints the initial average, threshold, both bracketing pairs, and the interpolated crossing time with an explicit method label. The bracketing pairs for both methods are:

| Case | Method | \(Q(0)\) | Threshold \(q_*\) | Previous \((t_{prev},Q_{prev})\) | First below threshold \((t_{cross},Q_{cross})\) |
|---|---|---:|---:|---:|---:|
| 3D A | Forward Euler | 0.331447792288 | 0.040 | (0.0716145833333, 0.0400472472140) | (0.0719401041667, 0.0396887799506) |
| 3D A | Backward Euler | 0.331447792288 | 0.040 | (0.0716145833333, 0.0400110365773) | (0.0719401041667, 0.0396523081108) |
| 3D B | Forward Euler | 0.331447792288 | 0.032 | (0.0683593750000, 0.0322245035800) | (0.0686848958333, 0.0318917589966) |
| 3D B | Backward Euler | 0.331447792288 | 0.032 | (0.0683593750000, 0.0322135246288) | (0.0686848958333, 0.0318804086390) |

For each case the CG solver executed roughly 3,700 solves across the diffusivity bisection and threshold evolution. Its maximum observed relative residual was approximately $9.84\times10^{-13}$, below the requested $10^{-12}$ tolerance. The maximum number of CG iterations per solve was three for these settings.


## 6. Room-scale extension: model, code, and limits

The required Part III numerical investigation remains the controlled Backward Euler comparison on the unit cube in `pt3.cpp`. The room simulation in `room_extension.cpp` is a separate extension; it does not replace the required single-stage method comparison.

The extension models temperature $T$ in a $6\times4\times3\,\mathrm m$ room on a $30\times20\times15$ cell-centred grid. It starts at $22^\circ\mathrm C$, with outdoor air at $35^\circ\mathrm C$. The air conditioner is represented as a spatially uniform cooling sink controlled by the room-mean temperature, with a $22^\circ\mathrm C$ target and a 20 kW capacity limit. It has no specified physical location or outlet. The effective directional diffusion coefficients are $(4,3,5)\times10^{-4}\,\mathrm{m^2/s}$; they are illustrative mixing parameters, not measured air properties.

Room size, equipment loads, HVAC performance, boundary exchange coefficients, and diffusivities are scenario assumptions chosen from ordinary room-scale experience. They are not fitted to data and do not constitute a validated prediction of an actual room.

Two equipment regions release heat into the room. “Rack 1 releases 750 W” means the code assigns 50% of its illustrative 1.5 kW electrical power as thermal input; “Rack 2 releases 600 W” means 50% of 1.2 kW. The source is distributed over each rack region with its total integrated power preserved. A window receives 40 W/m² absorbed solar flux and uses a Robin exchange condition. Wall and door patches also use Robin conditions. The door-opening coefficient changes at 30 s in the open-door case; the comparison case keeps the door closed. This Robin switch approximates stronger exchange with hot outdoor air and does not resolve a doorway airflow jet.

The program advances for 60 s with a 1 s explicit timestep. It reports room-wide means and maxima as well as a single grid-cell reading for the nominal door-sensor location $(4.8,0.1,1.0)\,\mathrm m$. With the current cell-centred grid and index mapping, that coordinate selects cell $(i,j,k)=(24,0,5)$, whose centre is $(4.9,0.1,1.1)\,\mathrm m$; the reported point value is therefore a nearby-cell approximation. The room mean covers all 9,000 cells. Trilinear interpolation could be used if the sensor value at the exact nominal coordinate is needed. Selected output is:

| Time (s) | Mean, door opens (°C) | Mean, door closed (°C) | Mean difference (°C) | Door point, opens (°C) | Door point, closed (°C) | Door-point difference (°C) | Max, door opens (°C) | Max, door closed (°C) | Max difference (°C) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22.0000 | 22.0000 | 0.0000 | 22.0000 | 22.0000 | 0.0000 | 22.0000 | 22.0000 | 0.0000 |
| 10 | 22.2523 | 22.2523 | 0.0000 | 22.0567 | 22.0567 | 0.0000 | 30.0411 | 30.0411 | 0.0000 |
| 20 | 22.4260 | 22.4260 | 0.0000 | 22.0325 | 22.0325 | 0.0000 | 37.9078 | 37.9078 | 0.0000 |
| 30 | 22.5453 | 22.5453 | 0.0000 | 21.9523 | 21.9523 | 0.0000 | 45.5366 | 45.5366 | 0.0000 |
| 31 | 22.5559 | 22.5549 | 0.0010 | 22.0894 | 21.9419 | 0.1474 | 46.2845 | 46.2845 | 0.0000 |
| 40 | 22.6349 | 22.6270 | 0.0079 | 23.1893 | 21.8334 | 1.3559 | 52.8818 | 52.8831 | -0.0013 |
| 50 | 22.6955 | 22.6828 | 0.0126 | 24.1732 | 21.6879 | 2.4853 | 59.9148 | 59.9197 | -0.0049 |
| 60 | 22.7362 | 22.7208 | 0.0154 | 24.9599 | 21.5242 | 3.4357 | 66.6225 | 66.6322 | -0.0097 |


At 60 s, the sensor difference is 3.4357°C, while the room-mean difference is only 0.0154°C. The sensor is close to the open door and responds locally to the stronger exchange with 35°C outdoor air. The maxima are 66.6225°C (door opens) and 66.6322°C (door stays closed), in the concentrated rack heat-source region; the star is not the global maximum. These hot spots result from the simplified localized heat source and diffusion-only treatment. All values are illustrative model outputs, not calibrated room predictions.

The PNG shows the 60 s horizontal slice nearest $z=0.8$ m for the open-door case, the closed-door case, and their temperature difference. The 2D GIF shows the slice over time. The 3D GIF shows three orthogonal temperature slices for the open-door case, with a separate plot comparing the door-sensor grid-cell value in the two cases. Its 3.44°C label is the local point difference at the mapped cell; it is not the whole-room mean difference. The room-mean difference at 60 s is 0.0154°C. The star marks the nominal sensor coordinate.

![Room extension layout and temperature illustration](room_extension_diagram.png)
![2D room temperature animation (GIF)](room_extension_animation.gif)  
![3D room temperature animation (GIF)](room_extension_3d_animation.gif)

### Well-posedness and when the model is unreliable

The anisotropic diffusion problem is well-posed under sufficiently regular initial and boundary data when its diffusion tensor is symmetric and uniformly positive definite. The code's positive directional coefficients satisfy the positivity assumption for the simplified constant-coefficient model. Dirichlet conditions prescribe temperature, Neumann conditions prescribe heat flux (zero flux is insulation), and Robin conditions model exchange with the surroundings. Here the room boundaries use Robin exchange, with a separate window patch, door state, and solar flux.

Pure diffusion is most defensible when airflow is weak. It can become materially inaccurate when HVAC jets, ventilation, or fans cause strong advection; when large temperature differences drive buoyant circulation; or when an open door creates a draft. The effective diffusivities and uniform AC sink approximate mixing and cooling but do not solve the airflow equations.

### Numerical robustness and limits

For the linear diffusion equation, Backward Euler remains stable for large diffusion coefficients, fine grids, and long integrations even when an explicit method would violate its timestep restriction. This makes it numerically robust for stiff diffusion problems, provided the sparse linear system is solved accurately. Stability does not guarantee accuracy for a large timestep: rapid source changes, short-lived transients, or rapidly changing boundary conditions still require adequate temporal resolution. This program keeps the timestep fixed at the assignment baseline so the methods can be compared fairly.

Forward Euler is simple and reliable for smooth data and moderate diffusivity when its timestep satisfies the stability bound. At the required \(N=16\) grid, the prescribed step is stable throughout the fitted diffusivity range. It becomes unsuitable if the mesh is refined or diffusivity increased without reducing \(\Delta t\), because errors can grow rapidly. CG is effective here because the Backward Euler matrix is symmetric positive definite and well-conditioned at this modest timestep. For larger grids or more extreme coefficients, a preconditioner and continued solver-residual checks would improve efficiency. Neither time integrator can compensate for a physical model that omits dominant airflow or inaccurate initial and boundary data.

## 7. Advantages, drawbacks, and conclusion

Forward Euler’s main advantage is its low cost and direct fit to `CSRMatrix::matvec`; its main drawback is the restrictive timestep required for stability on fine grids. Backward Euler is stable for any positive timestep for linear diffusion and can be advantageous for stiff problems, but it requires a sparse linear solve every step and may damp transients more strongly. In this controlled comparison both methods use the same timestep, so the numerical results isolate the effect of changing the time integration rather than changing the spatial or temporal resolution.

The Part III assignment implementation preserves the assigned CSR operator and inference pipeline while replacing Forward Euler with a CG-solved Backward Euler step. The separate `room_extension.cpp` implements the room scenario described in this chapter, but its results remain illustrative because its effective mixing, heat-transfer, and AC parameters have not been calibrated against measurements.

## References

1. Stanford PDE lecture notes, “The Initial-boundary-value Problem for Parabolic Equations”: [Lectures on PDE, Lecture 11](https://math.stanford.edu/~lms/lecs-on-pde.pdf).
2. NTU applied analysis notes, “Von Neumann stability analysis for finite difference methods”: [Applied Analysis notes, §5.3.5](https://www.math.ntu.edu.tw/~chern/notes/ApplAnalysis2018.pdf).
3. MIT, *A Heat Transfer Textbook*, discussion of initial data and Dirichlet, Neumann, and convective boundary conditions: [Heat Transfer Textbook](https://bpb-us-e1.wpmucdn.com/sites.mit.edu/dist/6/1810/files/2024/04/AHTTv600.pdf).
4. Example open-source 2D/3D heat-equation implementations: [cschpc/heat-equation](https://github.com/cschpc/heat-equation).
