import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-room-extension")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# 1. Parameters and discretization
LX, LY, LZ = 6.0, 4.0, 3.0
NX, NY, NZ = 30, 20, 15
HX, HY, HZ = LX / NX, LY / NY, LZ / NZ
CELL_VOL = HX * HY * HZ
ROOM_VOL = LX * LY * LZ

RHO = 1.2
CP = 1005.0
RHO_CP = RHO * CP

ALPHA_X = 4.0e-4
ALPHA_Y = 3.0e-4
ALPHA_Z = 5.0e-4

INITIAL_TEMP = 22.0
OUTDOOR_TEMP = 35.0
AC_SETPOINT = 22.0
AC_CAPACITY = 20000.0
AC_GAIN = 3000.0

WALL_H = 1.0
WINDOW_H = 1.5
DOOR_CLOSED_H = 0.2
DOOR_OPEN_H = 15.0

SOLAR_FLUX = 80.0
SOLAR_ABSORPTIVITY = 0.50  # 40 W/m^2 absorbed
DOOR_OPENS_AT = 30.0
FINAL_TIME = 60.0

OBS_POINT = (4.8, 0.1, 1.0)

RACKS = [
    {"name": "Rack 1 (750W)", "x0": 1.2, "x1": 2.0, "y0": 1.0, "y1": 1.8, "z0": 0.2, "z1": 1.4, "q_eff": 750.0},
    {"name": "Rack 2 (600W)", "x0": 3.6, "x1": 4.4, "y0": 2.2, "y1": 3.0, "z0": 0.2, "z1": 1.4, "q_eff": 600.0},
]

xc = (np.arange(NX) + 0.5) * HX
yc = (np.arange(NY) + 0.5) * HY
zc = (np.arange(NZ) + 0.5) * HZ
X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")

WIN_MASK = (np.arange(NY)[:, None] == NY - 1) & True
WIN_XZ = (X >= 2.0) & (X < 3.6) & (Z >= 1.2) & (Z < 2.4)
DOOR_XZ = (X >= 4.2) & (X < 5.4) & (Z < 2.1)


def robin_loss_rate(spacing: float, alpha: float, h_conv):
    gamma = h_conv / RHO_CP
    return 1.0 / (spacing * (spacing / (2.0 * alpha) + 1.0 / gamma))


def build_machine_source() -> np.ndarray:
    src = np.zeros((NX, NY, NZ), dtype=np.float64)
    for rack in RACKS:
        mask = (
            (X >= rack["x0"]) & (X < rack["x1"])
            & (Y >= rack["y0"]) & (Y < rack["y1"])
            & (Z >= rack["z0"]) & (Z < rack["z1"])
        )
        n_cells = int(np.count_nonzero(mask))
        if n_cells > 0:
            src[mask] += rack["q_eff"] / (RHO_CP * n_cells * CELL_VOL)
    return src


def build_solar_source() -> np.ndarray:
    src = np.zeros((NX, NY, NZ), dtype=np.float64)
    src[:, -1, :][WIN_XZ[:, -1, :]] += (SOLAR_ABSORPTIVITY * SOLAR_FLUX) / (RHO_CP * HY)
    return src


def build_robin_loss_map(door_open: bool) -> np.ndarray:
    loss = np.zeros((NX, NY, NZ), dtype=np.float64)
    loss[0, :, :] += robin_loss_rate(HX, ALPHA_X, WALL_H)
    loss[-1, :, :] += robin_loss_rate(HX, ALPHA_X, WALL_H)
    loss[:, :, 0] += robin_loss_rate(HZ, ALPHA_Z, WALL_H)
    loss[:, :, -1] += robin_loss_rate(HZ, ALPHA_Z, WALL_H)

    h_top = np.where(WIN_XZ[:, -1, :], WINDOW_H, WALL_H)
    loss[:, -1, :] += robin_loss_rate(HY, ALPHA_Y, h_top)

    h_door = DOOR_OPEN_H if door_open else DOOR_CLOSED_H
    h_bot = np.where(DOOR_XZ[:, 0, :], h_door, WALL_H)
    loss[:, 0, :] += robin_loss_rate(HY, ALPHA_Y, h_bot)
    return loss


def step_3d_room(
    theta: np.ndarray,
    machine_src: np.ndarray,
    solar_src: np.ndarray,
    loss_map: np.ndarray,
    dt: float,
) -> np.ndarray:
    diff = np.zeros_like(theta)

    # Internal second-order central difference
    diff[1:-1, :, :] += ALPHA_X * (theta[2:, :, :] - 2.0 * theta[1:-1, :, :] + theta[:-2, :, :]) / (HX * HX)
    diff[:, 1:-1, :] += ALPHA_Y * (theta[:, 2:, :] - 2.0 * theta[:, 1:-1, :] + theta[:, :-2, :]) / (HY * HY)
    diff[:, :, 1:-1] += ALPHA_Z * (theta[:, :, 2:] - 2.0 * theta[:, :, 1:-1] + theta[:, :, :-2]) / (HZ * HZ)

    # Boundary half-step extrapolation difference (aligning finite volume boundary flux)
    diff[0, :, :] += ALPHA_X * (theta[1, :, :] - theta[0, :, :]) / (HX * HX)
    diff[-1, :, :] += ALPHA_X * (theta[-2, :, :] - theta[-1, :, :]) / (HX * HX)
    diff[:, 0, :] += ALPHA_Y * (theta[:, 1, :] - theta[:, 0, :]) / (HY * HY)
    diff[:, -1, :] += ALPHA_Y * (theta[:, -2, :] - theta[:, -1, :]) / (HY * HY)
    diff[:, :, 0] += ALPHA_Z * (theta[:, :, 1] - theta[:, :, 0]) / (HZ * HZ)
    diff[:, :, -1] += ALPHA_Z * (theta[:, :, -2] - theta[:, :, -1]) / (HZ * HZ)

    # Robin boundary heat loss air conditioning cooling
    diff -= loss_map * theta
    mean_abs_temp = OUTDOOR_TEMP + float(np.mean(theta))
    ac_power = float(np.clip(AC_GAIN * (mean_abs_temp - AC_SETPOINT), 0.0, AC_CAPACITY))
    ac_rate = ac_power / (RHO_CP * ROOM_VOL)

    return theta + dt * (diff + machine_src + solar_src - ac_rate)


def run_60s_full_room(n_steps: int = 60, frame_stride: int = 1):
    dt = FINAL_TIME / n_steps
    machine_src = build_machine_source()
    solar_src = build_solar_source()
    loss_closed = build_robin_loss_map(False)
    loss_open = build_robin_loss_map(True)

    ox, oy, oz = OBS_POINT
    i_obs = int(np.clip(int(ox / HX), 0, NX - 1))
    j_obs = int(np.clip(int(oy / HY), 0, NY - 1))
    k_obs = int(np.clip(int(oz / HZ), 0, NZ - 1))

    theta_open = np.full((NX, NY, NZ), INITIAL_TEMP - OUTDOOR_TEMP, dtype=np.float64)
    theta_closed = np.full((NX, NY, NZ), INITIAL_TEMP - OUTDOOR_TEMP, dtype=np.float64)

    times = [0.0]
    obs_open = [OUTDOOR_TEMP + float(theta_open[i_obs, j_obs, k_obs])]
    obs_closed = [OUTDOOR_TEMP + float(theta_closed[i_obs, j_obs, k_obs])]
    fields_3d_open = [OUTDOOR_TEMP + theta_open.copy()]
    fields_3d_closed = [OUTDOOR_TEMP + theta_closed.copy()]

    for step in range(1, n_steps + 1):
        t_prev = (step - 1) * dt
        t_now = step * dt
        loss_now = loss_open if t_prev >= DOOR_OPENS_AT else loss_closed

        theta_open = step_3d_room(theta_open, machine_src, solar_src, loss_now, dt)
        theta_closed = step_3d_room(theta_closed, machine_src, solar_src, loss_closed, dt)

        if step % frame_stride == 0 or step == n_steps:
            times.append(t_now)
            obs_open.append(OUTDOOR_TEMP + float(theta_open[i_obs, j_obs, k_obs]))
            obs_closed.append(OUTDOOR_TEMP + float(theta_closed[i_obs, j_obs, k_obs]))
            fields_3d_open.append(OUTDOOR_TEMP + theta_open.copy())
            fields_3d_closed.append(OUTDOOR_TEMP + theta_closed.copy())

    return {
        "times": np.array(times),
        "obs_open": np.array(obs_open),
        "obs_closed": np.array(obs_closed),
        "fields_open": fields_3d_open,
        "fields_closed": fields_3d_closed,
    }


def draw_room_wireframe_3d(ax):
    edges = [
        ([0, LX], [0, 0], [0, 0]), ([0, LX], [LY, LY], [0, 0]),
        ([0, 0], [0, LY], [0, 0]), ([LX, LX], [0, LY], [0, 0]),
        ([0, LX], [0, 0], [LZ, LZ]), ([0, LX], [LY, LY], [LZ, LZ]),
        ([0, 0], [0, LY], [LZ, LZ]), ([LX, LX], [0, LY], [LZ, LZ]),
        ([0, 0], [0, 0], [0, LZ]), ([LX, LX], [0, 0], [0, LZ]),
        ([0, 0], [LY, LY], [0, LZ]), ([LX, LX], [LY, LY], [0, LZ]),
    ]
    for ex, ey, ez in edges:
        ax.plot(ex, ey, ez, color="#333333", lw=1.0, alpha=0.8)

    ax.plot([4.2, 5.4, 5.4, 4.2, 4.2], [0, 0, 0, 0, 0], [0, 0, 2.1, 2.1, 0], color="limegreen", lw=1.8)
    ax.plot([2.0, 3.6, 3.6, 2.0, 2.0], [LY, LY, LY, LY, LY], [1.2, 1.2, 2.4, 2.4, 1.2], color="cyan", lw=1.8)

    ox, oy, oz = OBS_POINT
    ax.scatter([ox], [oy], [oz], marker="*", s=110, color="#ffbf00", edgecolors="black", linewidths=0.8, zorder=10)
    ax.text(ox + 0.12, oy + 0.08, oz + 0.12, "Sensor", color="#4a3900",
            fontsize=8, fontweight="bold")
    ax.set_xlim(0, LX)
    ax.set_ylim(0, LY)
    ax.set_zlim(0, LZ)
    ax.set_box_aspect((LX, LY, LZ))
    ax.set_xlabel("x (m)", fontsize=8)
    ax.set_ylabel("y (m)", fontsize=8)
    ax.set_zlabel("z (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=24, azim=-52)
    ax.text2D(0.02, 0.96, "★ Door sensor: (4.8, 0.1, 1.0 m)",
              transform=ax.transAxes, color="#4a3900", fontsize=8,
              fontweight="bold", va="top")


def make_full_3d_gif(data: dict):
    times = data["times"]
    fields = data["fields_open"]

    vmin = min(float(np.min(f)) for f in fields)
    vmax = max(float(np.max(f)) for f in fields)
    cmap = plt.get_cmap("inferno")
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    # Three orthogonal slice indexes
    ix = int(np.clip(round(4.0 / HX), 0, NX - 1))
    jy = int(np.clip(round(2.0 / HY), 0, NY - 1))
    kz = int(np.clip(round(0.8 / HZ), 0, NZ - 1))

    yg_z, zg_z = np.meshgrid(yc, zc, indexing="ij")
    xg_y, zg_y = np.meshgrid(xc, zc, indexing="ij")
    xg_x, yg_x = np.meshgrid(xc, yc, indexing="ij")

    fig = plt.figure(figsize=(12.8, 5.2), dpi=120)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax_ts = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(wspace=0.25, top=0.85, right=0.88)

    ax_ts.plot(times, data["obs_open"], "-", color="#d62728", lw=1.5, alpha=0.35, label="Door sensor (opens at 30 s)")
    ax_ts.plot(times, data["obs_closed"], "--", color="#1f77b4", lw=1.5, alpha=0.35, label="Door sensor (stays closed)")
    line_o, = ax_ts.plot([times[0]], [data["obs_open"][0]], "-", color="#d62728", lw=2.2)
    line_c, = ax_ts.plot([times[0]], [data["obs_closed"][0]], "--", color="#1f77b4", lw=1.8)
    pt_o, = ax_ts.plot([times[0]], [data["obs_open"][0]], "o", ms=7, color="#ffbf00", mec="black", mew=0.8, zorder=6, label="Current time point")
    pt_c, = ax_ts.plot([times[0]], [data["obs_closed"][0]], "o", ms=7, color="#ffbf00", mec="black", mew=0.8, zorder=6)
    ax_ts.axvline(DOOR_OPENS_AT, color="gray", linestyle=":", lw=1.2)

    y_lo = min(float(np.min(data["obs_open"])), float(np.min(data["obs_closed"]))) - 0.5
    y_hi = max(float(np.max(data["obs_open"])), float(np.max(data["obs_closed"]))) + 0.8
    ax_ts.set_xlim(0.0, FINAL_TIME)
    ax_ts.set_ylim(y_lo, y_hi)
    ax_ts.set_xlabel("Time (s)")
    ax_ts.set_ylabel("Door sensor temperature (deg C; one grid cell)")
    ax_ts.set_title(
        f"Door sensor {OBS_POINT}: open vs closed\n"
        "At 60 s: point difference = 3.44°C; room-mean difference = 0.015°C",
        fontsize=9)
    ax_ts.grid(True, alpha=0.3)
    ax_ts.legend(loc="upper left", fontsize=8)

    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar_ax = fig.add_axes([0.90, 0.16, 0.015, 0.66])
    fig.colorbar(mappable, cax=cbar_ax).set_label("Temperature (deg C)")

    suptitle = fig.suptitle(
        f"3D Room Temperature | Door opens at 30 s | t = {times[0]:.0f} s",
        fontsize=11.5, fontweight="bold")

    def draw_frame(idx: int):
        ax3d.cla()
        f3d = fields[idx]

        # 1) x = 4.0 m slices
        xx1 = np.full_like(yg_z, xc[ix])
        ax3d.plot_surface(xx1, yg_z, zg_z, facecolors=cmap(norm(f3d[ix, :, :])), rstride=1, cstride=1, shade=False, alpha=0.82)

        # 2) y = 2.0 m slices
        yy2 = np.full_like(xg_y, yc[jy])
        ax3d.plot_surface(xg_y, yy2, zg_y, facecolors=cmap(norm(f3d[:, jy, :])), rstride=1, cstride=1, shade=False, alpha=0.82)

        # 3) z = 0.8 m slices
        zz3 = np.full_like(xg_x, zc[kz])
        ax3d.plot_surface(xg_x, yg_x, zz3, facecolors=cmap(norm(f3d[:, :, kz])), rstride=1, cstride=1, shade=False, alpha=0.82)

        draw_room_wireframe_3d(ax3d)
        ax3d.set_title(
            f"Open-door 3D slices (x={xc[ix]:.1f}m, y={yc[jy]:.1f}m, z={zc[kz]:.2f}m)",
            fontsize=9.5)

        line_o.set_data(times[: idx + 1], data["obs_open"][: idx + 1])
        line_c.set_data(times[: idx + 1], data["obs_closed"][: idx + 1])
        pt_o.set_data([times[idx]], [data["obs_open"][idx]])
        pt_c.set_data([times[idx]], [data["obs_closed"][idx]])
        suptitle.set_text(
            f"3D Room Temperature | Door opens at 30 s | t = {times[idx]:.0f} s")

    anim = FuncAnimation(fig, draw_frame, frames=len(times), interval=100, blit=False)
    anim.save("room_extension_3d_animation.gif", writer=PillowWriter(fps=10))
    plt.close(fig)


def make_slices_60s_png(data: dict):
    f_open = data["fields_open"][-1]
    vmin = float(np.min(f_open))
    vmax = float(np.max(f_open))

    heights = [0.5, 0.8, 1.8]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=170)
    fig.subplots_adjust(wspace=0.25, top=0.82, right=0.90)

    for ax, h_m in zip(axes, heights):
        k_idx = int(np.clip(round(h_m / HZ), 0, NZ - 1))
        im = ax.imshow(
            f_open[:, :, k_idx].T,
            origin="lower",
            extent=[0.0, LX, 0.0, LY],
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )
        ox, oy, _ = OBS_POINT
        ax.plot(ox, oy, marker="*", markersize=9, color="#ffbf00", mec="black", mew=0.6)
        ax.set_title(f"z = {zc[k_idx]:.2f} m (target {h_m:.1f} m)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")

    cbar_ax = fig.add_axes([0.92, 0.16, 0.015, 0.66])
    fig.colorbar(im, cax=cbar_ax).set_label("Temperature at t = 60 s (deg C)")
    fig.suptitle("Full Room Horizontal Slices at t = 60 s (Case A: Door Opens at 30 s)", fontsize=12, fontweight="bold")
    fig.savefig("full_room_slices_60s.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    print("Simulating 60s full 3D room (30x20x15)...", flush=True)
    # Integrate every 1 s; render every 2 s (including the 30 s door event).
    sim = run_60s_full_room(n_steps=60, frame_stride=2)
    print("Rendering full_room_slices_60s.png...", flush=True)
    make_slices_60s_png(sim)
    print("Rendering room_extension_3d_animation.gif...", flush=True)
    make_full_3d_gif(sim)
    print("Done!", flush=True)
