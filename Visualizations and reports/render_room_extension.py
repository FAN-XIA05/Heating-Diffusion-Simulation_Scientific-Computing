"""Render room_extension.cpp's illustrative 3D diffusion model with NumPy/Agg.

This script mirrors the C++ grid, source terms, Robin patches, AC controller,
and the 30 s open-door vs always-closed comparison. Its parameter values are
scenario assumptions because the assignment provides no room measurements.
"""

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-room-extension")

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.patches import Rectangle
import numpy as np


LX, LY, LZ = 6.0, 4.0, 3.0
NX, NY, NZ = 30, 20, 15
HX, HY, HZ = LX / NX, LY / NY, LZ / NZ
RHO_CP = 1.2 * 1005.0
ALPHA = (4.0e-4, 3.0e-4, 5.0e-4)
INITIAL_TEMP, OUTDOOR_TEMP = 22.0, 35.0
AC_SETPOINT, AC_CAPACITY, AC_GAIN = 22.0, 20000.0, 3000.0
WALL_H, WINDOW_H = 1.0, 1.5
DOOR_CLOSED_H, DOOR_OPEN_H = 0.2, 15.0
SOLAR_ABSORBED = 0.50 * 80.0
DOOR_OPENS_AT, FINAL_TIME = 30, 60
DT = 1.0

x = (np.arange(NX) + 0.5) * HX
y = (np.arange(NY) + 0.5) * HY
z = (np.arange(NZ) + 0.5) * HZ
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
CELL_VOLUME = HX * HY * HZ


def robin_loss(axis, hconv):
    spacing = (HX, HY, HZ)[axis]
    alpha = ALPHA[axis]
    gamma = hconv / RHO_CP
    return 1.0 / (spacing * (spacing / (2.0 * alpha) + 1.0 / gamma))


def build_operator(door_open):
    """Return diagonal and neighbour weights for the C++ CSR diffusion matrix."""
    diagonal = np.zeros((NX, NY, NZ), dtype=float)
    neighbours = []

    for axis, (count, spacing, alpha) in enumerate(zip((NX, NY, NZ), (HX, HY, HZ), ALPHA)):
        weight = alpha / spacing**2
        for side in (-1, 1):
            sl_dst = [slice(None)] * 3
            sl_src = [slice(None)] * 3
            if side < 0:
                sl_dst[axis] = slice(1, None)
                sl_src[axis] = slice(None, -1)
            else:
                sl_dst[axis] = slice(None, -1)
                sl_src[axis] = slice(1, None)
            diagonal[tuple(sl_dst)] -= weight
            neighbours.append((tuple(sl_dst), tuple(sl_src), weight))

    for axis, side in ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)):
        face_slice = [slice(None)] * 3
        face_slice[axis] = 0 if side < 0 else -1
        face_slice = tuple(face_slice)
        face_h = np.full(diagonal[face_slice].shape, WALL_H, dtype=float)

        if axis == 1 and side == -1:
            xx, zz = np.meshgrid(x, z, indexing="ij")
            is_door = (xx >= 4.2) & (xx < 5.4) & (zz < 2.1)
            face_h[is_door] = DOOR_OPEN_H if door_open else DOOR_CLOSED_H

        if axis == 1 and side == 1:  # exterior y=LY: window patch
            xx, zz = np.meshgrid(x, z, indexing="ij")
            is_window = (xx >= 2.0) & (xx < 3.6) & (zz >= 1.2) & (zz < 2.4)
            face_h[is_window] = WINDOW_H

        rate = robin_loss(axis, face_h)
        diagonal[face_slice] -= rate

    return diagonal, neighbours


def diffuse(operator, field):
    diagonal, neighbours = operator
    out = diagonal * field
    for dst, src, weight in neighbours:
        out[dst] += weight * field[src]
    return out


def build_machine_source():
    source = np.zeros((NX, NY, NZ), dtype=float)
    racks = [
        ((1.2, 2.0, 1.0, 1.8, 0.2, 1.4), 1500.0, 0.50),
        ((3.6, 4.4, 2.2, 3.0, 0.2, 1.4), 1200.0, 0.50),
    ]
    for (x0, x1, y0, y1, z0, z1), power, fraction in racks:
        mask = ((X >= x0) & (X < x1) & (Y >= y0) & (Y < y1) &
                (Z >= z0) & (Z < z1))
        volume = np.count_nonzero(mask) * CELL_VOLUME
        source[mask] += fraction * power / (RHO_CP * volume)
    return source


def build_solar_source():
    source = np.zeros((NX, NY, NZ), dtype=float)
    window = ((X[:, -1, :] >= 2.0) & (X[:, -1, :] < 3.6) &
              (Z[:, -1, :] >= 1.2) & (Z[:, -1, :] < 2.4))
    source[:, -1, :][window] += SOLAR_ABSORBED / (RHO_CP * HY)
    return source


def advance(field, operator, machine, solar):
    mean_abs = OUTDOOR_TEMP + np.mean(field)
    ac_power = np.clip(AC_GAIN * (mean_abs - AC_SETPOINT), 0.0, AC_CAPACITY)
    ac_rate = ac_power / (RHO_CP * LX * LY * LZ)
    return field + DT * (diffuse(operator, field) + machine + solar - ac_rate)


def simulate():
    op_closed = build_operator(False)
    op_open = build_operator(True)
    machine = build_machine_source()
    solar = build_solar_source()
    theta_open = np.full((NX, NY, NZ), INITIAL_TEMP - OUTDOOR_TEMP, dtype=float)
    theta_closed = theta_open.copy()
    snapshots = {0: (theta_open.copy(), theta_closed.copy())}

    for t in range(1, FINAL_TIME + 1):
        theta_open = advance(theta_open, op_closed if t <= DOOR_OPENS_AT else op_open,
                             machine, solar)
        theta_closed = advance(theta_closed, op_closed, machine, solar)
        snapshots[t] = (theta_open.copy(), theta_closed.copy())
    return snapshots


def abs_temp(theta):
    return theta + OUTDOOR_TEMP


def room_mean(theta):
    return float(np.mean(abs_temp(theta)))


def room_max(theta):
    return float(np.max(abs_temp(theta)))


def door_sensor(theta):
    i, j, k = int(4.8 / HX), int(0.1 / HY), int(1.0 / HZ)
    return float(abs_temp(theta)[i, j, k])


def rectangle_overlays(ax):
    ax.add_patch(Rectangle((1.2, 1.0), 0.8, 0.8, fill=False, ls="--", lw=1.5,
                           ec="grey"))
    ax.text(1.6, 1.4, "Rack 1\n750 W", ha="center", va="center", color="grey", fontsize=8)
    ax.add_patch(Rectangle((3.6, 2.2), 0.8, 0.8, fill=False, ls="--", lw=1.5,
                           ec="grey"))
    ax.text(4.0, 2.6, "Rack 2\n600 W", ha="center", va="center", color="grey", fontsize=8)
    ax.plot([2.0, 3.6], [LY, LY], lw=5, color="cyan", solid_capstyle="butt")
    ax.text(2.8, LY - 0.08, "Window", ha="center", va="top", color="cyan", fontsize=8)
    ax.plot([4.2, 5.4], [0, 0], lw=5, color="lime", solid_capstyle="butt")
    ax.text(4.8, 0.16, "Door", ha="center", va="bottom", color="lime", fontsize=8)
    ax.scatter([4.8], [0.1], marker="*", s=80, c="yellow", ec="black", label="door sensor")


def save_final_png(snapshots):
    theta_open, theta_closed = snapshots[FINAL_TIME]
    iz = int(np.argmin(np.abs(z - 0.8)))  # nearest cell-centre slice
    open_slice = abs_temp(theta_open[:, :, iz]).T
    closed_slice = abs_temp(theta_closed[:, :, iz]).T
    difference = open_slice - closed_slice
    extent = (0, LX, 0, LY)
    vmin = min(float(open_slice.min()), float(closed_slice.min()))
    vmax = max(float(open_slice.max()), float(closed_slice.max()))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), constrained_layout=True)
    panels = [
        (open_slice, f"Door opens at {DOOR_OPENS_AT} s", "inferno", vmin, vmax),
        (closed_slice, "Door stays closed", "inferno", vmin, vmax),
        (difference, "Open minus closed", "coolwarm",
         -max(abs(difference.min()), abs(difference.max()), 0.02),
         max(abs(difference.min()), abs(difference.max()), 0.02)),
    ]
    for ax, (data, title, cmap, lo, hi) in zip(axes, panels):
        im = ax.imshow(data, origin="lower", extent=extent, aspect="equal",
                       cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        rectangle_overlays(ax)
        ax.legend(loc="upper right", framealpha=0.9, fontsize=8)
        ax.set(xlim=(0, LX), ylim=(0, LY), xlabel="x (m)", ylabel="y (m)", title=title)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Temperature (°C)" if ax is not axes[2]
                     else "Temperature difference (°C)")
    fig.suptitle("Room extension at 60 s; cell-centre slice z = {:.1f} m\n"
                 "Illustrative parameters: outdoor 35°C, AC limit 20 kW".format(z[iz]))
    fig.savefig("room_extension_diagram.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_animation(snapshots):
    from matplotlib.animation import FuncAnimation

    times = list(range(0, FINAL_TIME + 1))
    iz = int(np.argmin(np.abs(z - 0.8)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    initial_open, initial_closed = snapshots[0]
    extent = (0, LX, 0, LY)
    images = []
    for ax, field, title in zip(axes, (initial_open, initial_closed),
                                ("Door opens at 30 s", "Door stays closed")):
        image = ax.imshow(abs_temp(field[:, :, iz]).T, origin="lower", extent=extent,
                          aspect="equal", cmap="inferno", vmin=20, vmax=70,
                          interpolation="nearest", animated=True)
        rectangle_overlays(ax)
        ax.legend(loc="upper right", framealpha=0.9, fontsize=8)
        ax.set(xlim=(0, LX), ylim=(0, LY), xlabel="x (m)", ylabel="y (m)", title=title)
        images.append(image)
    fig.colorbar(images[0], ax=axes, shrink=0.82, label="Temperature (°C)")
    title = fig.suptitle("Room thermal field, t = 0 s; z = {:.1f} m".format(z[iz]))

    def update(t):
        op, cl = snapshots[t]
        images[0].set_data(abs_temp(op[:, :, iz]).T)
        images[1].set_data(abs_temp(cl[:, :, iz]).T)
        title.set_text("Room thermal field, t = {} s; z = {:.1f} m".format(t, z[iz]))
        return (*images, title)

    animation = FuncAnimation(fig, update, frames=times, interval=100, blit=False)
    animation.save("room_extension_animation.gif", writer=PillowWriter(fps=10))
    plt.close(fig)


def main():
    snapshots = simulate()
    save_final_png(snapshots)
    save_animation(snapshots)
    print("Saved room_extension_diagram.png and room_extension_animation.gif")
    for t in (0, 30, 31, 40, 50, 60):
        op, cl = snapshots[t]
        print(f"t={t:2d}s mean(open/closed)={room_mean(op):.4f}/{room_mean(cl):.4f} C; "
              f"door point(open/closed)={door_sensor(op):.4f}/{door_sensor(cl):.4f} C; "
              f"max(open/closed)={room_max(op):.4f}/{room_max(cl):.4f} C")


if __name__ == "__main__":
    main()
