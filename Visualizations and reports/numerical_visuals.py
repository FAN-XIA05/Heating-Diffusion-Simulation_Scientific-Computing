import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

N_GRID = 16
H = 1.0 / N_GRID
DT = (H * H) / 12.0
T_OBS = 1.0 / 24.0
CG_REL_TOL = 1.0e-12

CASES = [
    {
        "label": "3D A",
        "xs": 0.37,
        "ys": 0.43,
        "zs": 0.61,
        "u_obs": 0.299423167500521,
        "q_star": 0.040,
        "alpha_fe": 0.893761783838,
        "alpha_be": 0.902557820082,
        "t_star_fe": 0.0716574880950,
        "t_star_be": 0.0716245982504,
    },
    {
        "label": "3D B",
        "xs": 0.41,
        "ys": 0.57,
        "zs": 0.34,
        "u_obs": 0.235155871713616,
        "q_star": 0.032,
        "alpha_fe": 1.03879478574,
        "alpha_be": 1.05014899373,
        "t_star_fe": 0.0685790046982,
        "t_star_be": 0.0685680311955,
    },
]


def initial_field(n_grid: int = N_GRID, h: float = H) -> np.ndarray:
    coords = np.linspace(0.0, 1.0, n_grid + 1)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    u = (
        (np.sin(np.pi * X) + 0.3 * np.sin(2.0 * np.pi * X))
        * np.sin(np.pi * Y)
        * np.sin(np.pi * Z)
    )
    u[0, :, :] = u[-1, :, :] = 0.0
    u[:, 0, :] = u[:, -1, :] = 0.0
    u[:, :, 0] = u[:, :, -1] = 0.0
    return u


def laplacian_3d(u: np.ndarray, h: float = H) -> np.ndarray:
    lap = np.zeros_like(u)
    inv_h2 = 1.0 / (h * h)
    lap[1:-1, 1:-1, 1:-1] = inv_h2 * (
        u[2:, 1:-1, 1:-1]
        + u[:-2, 1:-1, 1:-1]
        + u[1:-1, 2:, 1:-1]
        + u[1:-1, :-2, 1:-1]
        + u[1:-1, 1:-1, 2:]
        + u[1:-1, 1:-1, :-2]
        - 6.0 * u[1:-1, 1:-1, 1:-1]
    )
    return lap


def apply_implicit_operator(x_int: np.ndarray, alpha: float, dt: float, h: float = H) -> np.ndarray:
    """Applies (I - alpha * dt * L_h) on interior unknowns."""
    full = np.zeros((N_GRID + 1, N_GRID + 1, N_GRID + 1))
    full[1:-1, 1:-1, 1:-1] = x_int.reshape((N_GRID - 1, N_GRID - 1, N_GRID - 1))
    lap_int = laplacian_3d(full, h)[1:-1, 1:-1, 1:-1].ravel()
    return x_int - alpha * dt * lap_int


def cg_solve_with_history(
    rhs_int: np.ndarray,
    init_guess_int: np.ndarray,
    alpha: float,
    dt: float = DT,
    tol: float = CG_REL_TOL,
    max_iters: int = 200,
):
    """Returns (solution_int, rel_residuals_by_iter) where index 0 is initial relative residual."""
    rhs_norm = float(np.linalg.norm(rhs_int))
    if rhs_norm == 0.0:
        return np.zeros_like(rhs_int), [0.0]

    x = init_guess_int.copy()
    r = rhs_int - apply_implicit_operator(x, alpha, dt)
    p = r.copy()
    rr = float(np.dot(r, r))
    rel_hist = [float(np.sqrt(rr) / rhs_norm)]
    if rel_hist[0] <= tol:
        return x, rel_hist

    for _ in range(max_iters):
        Ap = apply_implicit_operator(p, alpha, dt)
        pAp = float(np.dot(p, Ap))
        if not np.isfinite(pAp) or pAp <= 0.0:
            break
        step = rr / pAp
        x = x + step * p
        r = r - step * Ap
        rr_new = float(np.dot(r, r))
        rel_res = float(np.sqrt(rr_new) / rhs_norm)
        rel_hist.append(rel_res)
        if rel_res <= tol:
            break
        beta = rr_new / rr
        p = r + beta * p
        rr = rr_new

    return x, rel_hist


def backward_euler_step(u: np.ndarray, alpha: float, dt: float = DT) -> np.ndarray:
    u_int = u[1:-1, 1:-1, 1:-1].ravel()
    sol_int, _ = cg_solve_with_history(u_int, u_int, alpha, dt)
    u_next = np.zeros_like(u)
    u_next[1:-1, 1:-1, 1:-1] = sol_int.reshape((N_GRID - 1, N_GRID - 1, N_GRID - 1))
    return u_next


def trilinear(u: np.ndarray, xs: float, ys: float, zs: float, h: float = H) -> float:
    i = min(max(int(np.floor(xs / h)), 0), N_GRID - 1)
    j = min(max(int(np.floor(ys / h)), 0), N_GRID - 1)
    k = min(max(int(np.floor(zs / h)), 0), N_GRID - 1)

    xi = (xs - i * h) / h
    eta = (ys - j * h) / h
    zeta = (zs - k * h) / h

    c000 = u[i, j, k]
    c100 = u[i + 1, j, k]
    c010 = u[i, j + 1, k]
    c110 = u[i + 1, j + 1, k]
    c001 = u[i, j, k + 1]
    c101 = u[i + 1, j, k + 1]
    c011 = u[i, j + 1, k + 1]
    c111 = u[i + 1, j + 1, k + 1]

    return float(
        (1.0 - zeta)
        * (
            (1.0 - eta) * ((1.0 - xi) * c000 + xi * c100)
            + eta * ((1.0 - xi) * c010 + xi * c110)
        )
        + zeta
        * (
            (1.0 - eta) * ((1.0 - xi) * c001 + xi * c101)
            + eta * ((1.0 - xi) * c011 + xi * c111)
        )
    )


def left_half_average(u: np.ndarray, n_grid: int = N_GRID, h: float = H) -> float:
    half_idx = n_grid // 2
    wx = np.ones(half_idx + 1)
    wx[0] = 0.5
    wx[-1] = 0.5

    wy = np.ones(n_grid + 1)
    wy[0] = 0.5
    wy[-1] = 0.5

    wz = np.ones(n_grid + 1)
    wz[0] = 0.5
    wz[-1] = 0.5

    weighted_sum = np.einsum("i,j,k,ijk->", wx, wy, wz, u[: half_idx + 1, :, :])
    return float(2.0 * (h ** 3) * weighted_sum)


def simulate_cooling_until_cross(alpha: float, q_star: float, backward: bool):
    n_steps = int(round(T_OBS / DT))
    u = initial_field()
    t_list = [0.0]
    q_list = [left_half_average(u)]

    step = 0
    while q_list[-1] > q_star and step < 5000:
        step += 1
        if backward:
            u = backward_euler_step(u, alpha, DT)
        else:
            u = u + alpha * DT * laplacian_3d(u, H)
        t_list.append(step * DT)
        q_list.append(left_half_average(u))

    t_arr = np.array(t_list)
    q_arr = np.array(q_list)
    cross_idx = int(np.where(q_arr <= q_star)[0][0])
    prev_idx = max(0, cross_idx - 1)
    return t_arr, q_arr, prev_idx, cross_idx


def sensor_at_obs(alpha: float, xs: float, ys: float, zs: float, backward: bool) -> float:
    n_steps = int(round(T_OBS / DT))
    u = initial_field()
    for _ in range(n_steps):
        if backward:
            u = backward_euler_step(u, alpha, DT)
        else:
            u = u + alpha * DT * laplacian_3d(u, H)
    return trilinear(u, xs, ys, zs)


def plot_cooling_curves_and_zoom():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.subplots_adjust(wspace=0.26, top=0.84)

    for ax, c in zip(axes, CASES):
        t_fe, q_fe, p_fe, x_fe = simulate_cooling_until_cross(c["alpha_fe"], c["q_star"], False)
        t_be, q_be, p_be, x_be = simulate_cooling_until_cross(c["alpha_be"], c["q_star"], True)

        ax.plot(t_fe, q_fe, label="Forward Euler Q(t)", color="#1f77b4", linewidth=2.0)
        ax.plot(t_be, q_be, "--", label="Backward Euler Q(t)", color="#ff7f0e", linewidth=2.0)
        ax.axhline(c["q_star"], color="#d62728", linestyle=":", linewidth=1.3, label=f"Threshold q* = {c['q_star']:.3f}")

        ax.set_title(f"Case {c['label']}: Left-Half Mean Q(t)")
        ax.set_xlabel("Time t")
        ax.set_ylabel("Q(t)")
        ax.set_xlim(0.0, max(t_fe[x_fe], t_be[x_be]) * 1.03)
        ax.set_ylim(0.0, max(float(np.max(q_fe)), float(np.max(q_be))) * 1.06)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

        ax_ins = ax.inset_axes([0.14, 0.16, 0.46, 0.44])
        t_left = min(t_fe[p_fe], t_be[p_be]) - 0.5 * DT
        t_right = max(t_fe[x_fe], t_be[x_be]) + 0.5 * DT
        q_low = min(q_fe[x_fe], q_be[x_be], c["q_star"]) * 0.996
        q_high = max(q_fe[p_fe], q_be[p_be], c["q_star"]) * 1.004

        ax_ins.plot(t_fe[p_fe : x_fe + 1], q_fe[p_fe : x_fe + 1], "-o", color="#1f77b4", markersize=4, linewidth=1.6)
        ax_ins.plot(t_be[p_be : x_be + 1], q_be[p_be : x_be + 1], "--s", color="#ff7f0e", markersize=4, linewidth=1.6)
        ax_ins.axhline(c["q_star"], color="#d62728", linestyle=":", linewidth=1.1)

        ax_ins.plot(c["t_star_fe"], c["q_star"], "x", color="#0b3c6d", markersize=6, label="t* FE")
        ax_ins.plot(c["t_star_be"], c["q_star"], "+", color="#9e3d00", markersize=7, label="t* BE")


        ax_ins.annotate(
            f"({t_fe[p_fe]:.5f}, {q_fe[p_fe]:.5f})",
            xy=(t_fe[p_fe], q_fe[p_fe]),
            xytext=(0, 8),
            textcoords="offset points",
            fontsize=6.5,
            color="#1f77b4",
        )
        ax_ins.annotate(
            f"({t_fe[x_fe]:.5f}, {q_fe[x_fe]:.5f})",
            xy=(t_fe[x_fe], q_fe[x_fe]),
            xytext=(-10, -13),
            textcoords="offset points",
            fontsize=6.5,
            color="#1f77b4",
        )

        ax_ins.set_xlim(t_left, t_right)
        ax_ins.set_ylim(q_low, q_high)
        ax_ins.tick_params(labelsize=7)
        ax_ins.grid(True, alpha=0.25)
        ax_ins.set_title("Zoom near q* crossing", fontsize=8)
        ax.indicate_inset_zoom(ax_ins, edgecolor="gray", alpha=0.7)

    fig.suptitle(
        "Forward vs. Backward Euler Cooling Curves & Crossing Interpolation (Diff ~ 1e-5)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig("cooling_curves_zoom.png", bbox_inches="tight")
    plt.close(fig)


def plot_residual_bisection_curves():
    alphas = np.linspace(0.5, 1.5, 41)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=180)
    fig.subplots_adjust(wspace=0.26, top=0.83)

    for ax, c in zip(axes, CASES):
        r_fe = [sensor_at_obs(a, c["xs"], c["ys"], c["zs"], False) - c["u_obs"] for a in alphas]
        r_be = [sensor_at_obs(a, c["xs"], c["ys"], c["zs"], True) - c["u_obs"] for a in alphas]

        ax.plot(alphas, r_fe, color="#1f77b4", linewidth=2.0, label="R(alpha) Forward Euler")
        ax.plot(alphas, r_be, "--", color="#ff7f0e", linewidth=2.0, label="R(alpha) Backward Euler")
        ax.axhline(0.0, color="black", linewidth=1.0)

        ax.axvline(c["alpha_fe"], color="#1f77b4", linestyle=":", linewidth=1.3, label=f"alpha_hat FE = {c['alpha_fe']:.6f}")
        ax.axvline(c["alpha_be"], color="#ff7f0e", linestyle="-.", linewidth=1.3, label=f"alpha_hat BE = {c['alpha_be']:.6f}")
        ax.plot(c["alpha_fe"], 0.0, "o", color="#1f77b4", markersize=6)
        ax.plot(c["alpha_be"], 0.0, "s", color="#ff7f0e", markersize=6)

        ax.set_title(f"Case {c['label']}: Sensor Residual R(alpha) on [0.5, 1.5]")
        ax.set_xlabel("alpha")
        ax.set_ylabel("R(alpha) = S(alpha) - u_obs")
        ax.set_xlim(0.5, 1.5)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Sensor Residual Curves & Root Shift (Backward Euler Slightly Higher alpha_hat)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig("residual_bisection_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_cg_residual_convergence():
    u0 = initial_field()
    rhs_int = u0[1:-1, 1:-1, 1:-1].ravel()

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=180)
    styles = [
        ("Case 3D A (alpha_hat BE)", CASES[0]["alpha_be"], "-o", "#1f77b4"),
        ("Case 3D B (alpha_hat BE)", CASES[1]["alpha_be"], "--s", "#ff7f0e"),
    ]

    for label, alpha_val, marker, color in styles:
        _, rel_hist = cg_solve_with_history(rhs_int, rhs_int, alpha_val, DT, CG_REL_TOL, 200)
        iters = np.arange(0, len(rel_hist))
        ax.semilogy(iters, rel_hist, marker, color=color, linewidth=2.0, markersize=6, label=f"{label} ({len(rel_hist)-1} iters)")

    ax.axhline(CG_REL_TOL, color="#d62728", linestyle=":", linewidth=1.5, label=f"Tolerance = {CG_REL_TOL:.0e}")
    ax.set_title("Backward Euler Single-Step CG Relative Residual Decay")
    ax.set_xlabel("CG Iteration Count")
    ax.set_ylabel("Relative Residual ||b - A x||_2 / ||b||_2")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlim(-0.15, 3.3)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)

    fig.savefig("cg_residual_convergence.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    print("Generating cooling_curves_zoom.png...", flush=True)
    plot_cooling_curves_and_zoom()
    print("Generating residual_bisection_curves.png...", flush=True)
    plot_residual_bisection_curves()
    print("Generating cg_residual_convergence.png...", flush=True)
    plot_cg_residual_convergence()
    print("Done! Generated all three numerical comparison figures.", flush=True)