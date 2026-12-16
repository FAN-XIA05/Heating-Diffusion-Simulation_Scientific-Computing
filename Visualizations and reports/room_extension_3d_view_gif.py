import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d.art3d as art3d
from matplotlib.colors import Normalize
from PIL import Image

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
})

GIF_PATH = Path(__file__).resolve().parent / "room_extension_3d_view.gif"

# 1. Model constants 
LX, LY, LZ = 6.0, 4.0, 3.0
NX, NY, NZ = 30, 20, 15
HX, HY, HZ = LX / NX, LY / NY, LZ / NZ          # all 0.2 m

RHO_CP = 1.2 * 1005.0                            # J/(m^3 K)
ALPHA_X, ALPHA_Y, ALPHA_Z = 4.0e-4, 3.0e-4, 5.0e-4
WX, WY, WZ = ALPHA_X / HX**2, ALPHA_Y / HY**2, ALPHA_Z / HZ**2

T_INIT, T_OUT = 22.0, 35.0                       # °C
AC_SETPOINT, AC_CAPACITY, AC_GAIN = 22.0, 20000.0, 3000.0
WALL_H, WINDOW_H, DOOR_CLOSED_H, DOOR_OPEN_H = 1.0, 1.5, 0.2, 15.0
SOLAR_ABS = 0.50 * 80.0                          # absorbed W/m^2
DOOR_OPENS_AT, FINAL_TIME = 30.0, 60.0
SAFETY = 0.5

RACKS = [("Rack 1", (1.2, 2.0, 1.0, 1.8, 0.2, 1.4), 1500.0, 0.50),
         ("Rack 2", (3.6, 4.4, 2.2, 3.0, 0.2, 1.4), 1200.0, 0.50)]

# 2. Static fields: masks, Robin rates, sources
_xc = (np.arange(NX) + 0.5) * HX
_yc = (np.arange(NY) + 0.5) * HY
_zc = (np.arange(NZ) + 0.5) * HZ
_Xc, _Yc, _Zc = np.meshgrid(_xc, _yc, _zc, indexing="ij")

_x_win = (_xc >= 2.0) & (_xc < 3.6)              # (NX,) window x-range
_z_win = (_zc >= 1.2) & (_zc < 2.4)              # (NZ,) window z-range
_x_door = (_xc >= 4.2) & (_xc < 5.4)             # (NX,) door x-range
_z_door = _zc < 2.1                              # (NZ,) door z-range
WINDOW_2D = _x_win[:, None] & _z_win[None, :]    # (NX, NZ) on YMax face
DOOR_2D = _x_door[:, None] & _z_door[None, :]    # (NX, NZ) on YMin face
WINDOW_3D = np.zeros((NX, NY, NZ), bool); WINDOW_3D[:, NY - 1, :] = WINDOW_2D
DOOR_3D = np.zeros((NX, NY, NZ), bool); DOOR_3D[:, 0, :] = DOOR_2D

RACK_3D = np.zeros((NX, NY, NZ), bool)
for _name, _box, _p, _eta in RACKS:
    RACK_3D |= (_Xc >= _box[0]) & (_Xc < _box[1]) & (_Yc >= _box[2]) \
             & (_Yc < _box[3]) & (_Zc >= _box[4]) & (_Zc < _box[5])

_cell_volume = HX * HY * HZ
MACHINE = np.zeros((NX, NY, NZ))
for _name, _box, _p, _eta in RACKS:
    _sel = ((_Xc >= _box[0]) & (_Xc < _box[1]) & (_Yc >= _box[2])
            & (_Yc < _box[3]) & (_Zc >= _box[4]) & (_Zc < _box[5]))
    _vol = _sel.sum() * _cell_volume
    MACHINE[_sel] += _eta * _p / (RHO_CP * _vol)  # K/s, eta*P spread over rack volume

SOLAR = np.zeros((NX, NY, NZ))
SOLAR[WINDOW_3D] = SOLAR_ABS / (RHO_CP * HY)     # q''*A/(rho*cp*V) = q''/(rho*cp*HY)

# neighbour counts (missing neighbours contribute nothing, like the CSR rows)
CX = np.full((NX, 1, 1), 2.0); CX[0] = CX[-1] = 1.0
CY = np.full((1, NY, 1), 2.0); CY[:, 0] = CY[:, -1] = 1.0
CZ = np.full((1, 1, NZ), 2.0); CZ[:, :, 0] = CZ[:, :, -1] = 1.0

def robin_rate(h, d, a):
    """gamma = h/(rho*cp); rate = 1/(d*(d/(2a) + 1/gamma))  [1/s]."""
    return 1.0 / (d * (d / (2.0 * a) + RHO_CP / h))

def build_robin(door_h):
    """Per-cell Robin loss rate with the door patch at the given conductance."""
    R = np.zeros((NX, NY, NZ))
    R[0, :, :] += robin_rate(WALL_H, HX, ALPHA_X)
    R[-1, :, :] += robin_rate(WALL_H, HX, ALPHA_X)
    Ry = np.zeros((NX, NY, NZ)); Ry[:, 0, :] = robin_rate(WALL_H, HY, ALPHA_Y)
    Ry[:, 0, :][DOOR_2D] = robin_rate(door_h, HY, ALPHA_Y)
    R += Ry
    Rw = np.zeros((NX, NY, NZ)); Rw[:, -1, :] = robin_rate(WALL_H, HY, ALPHA_Y)
    Rw[:, -1, :][WINDOW_2D] = robin_rate(WINDOW_H, HY, ALPHA_Y)
    R += Rw
    R[:, :, 0] += robin_rate(WALL_H, HZ, ALPHA_Z)
    R[:, :, -1] += robin_rate(WALL_H, HZ, ALPHA_Z)
    return R

ROBIN_CLOSED = build_robin(DOOR_CLOSED_H)
ROBIN_OPEN = build_robin(DOOR_OPEN_H)

# 3. Time stepping 
def diffusion(theta, R):
    """Sum w*(theta_nb - theta) over EXISTING neighbours, minus R*theta."""
    P = np.zeros((NX + 2, NY + 2, NZ + 2))
    P[1:-1, 1:-1, 1:-1] = theta
    return (WX * (P[:-2, 1:-1, 1:-1] + P[2:, 1:-1, 1:-1] - CX * theta)
            + WY * (P[1:-1, :-2, 1:-1] + P[1:-1, 2:, 1:-1] - CY * theta)
            + WZ * (P[1:-1, 1:-1, :-2] + P[1:-1, 1:-1, 2:] - CZ * theta)
            - R * theta)

def advance(theta, R, dt):
    d = diffusion(theta, R)
    mean_abs = T_OUT + theta.mean()
    ac_power = min(max(AC_GAIN * (mean_abs - AC_SETPOINT), 0.0), AC_CAPACITY)
    ac_rate = ac_power / (RHO_CP * LX * LY * LZ)
    theta += dt * (d + MACHINE + SOLAR - ac_rate)

# stability bound over both operators (C++: min of the two stable_timestep values)
_decay = np.maximum((WX * CX + WY * CY + WZ * CZ + ROBIN_CLOSED).max(),
                    (WX * CX + WY * CY + WZ * CZ + ROBIN_OPEN).max())
dt_max = 1.0 / _decay
dt = min(1.0, SAFETY * dt_max)
steps = int(math.ceil(FINAL_TIME / dt))
actual_dt = FINAL_TIME / steps
print(f"Stability bound dt <= {dt_max:.4f} s  (C++: 15.4835); "
      f"run dt = {actual_dt:.4f} s, steps = {steps}")

th_open = np.full((NX, NY, NZ), T_INIT - T_OUT)
th_closed = np.full((NX, NY, NZ), T_INIT - T_OUT)
frames = [(0.0, th_open.copy(), th_closed.copy())]

REF = {  # t: (mean_o, mean_c, door_o, door_c, max_o, max_c)  from room_extension.cpp
    0: (22.0000, 22.0000, 22.0000, 22.0000, 22.0000, 22.0000),
    10: (22.2523, 22.2523, 22.0567, 22.0567, 30.0411, 30.0411),
    20: (22.4260, 22.4260, 22.0325, 22.0325, 37.9078, 37.9078),
    30: (22.5453, 22.5453, 21.9523, 21.9523, 45.5366, 45.5366),
    31: (22.5559, 22.5549, 22.0894, 21.9419, 46.2845, 46.2845),
    40: (22.6349, 22.6270, 23.1893, 21.8334, 52.8818, 52.8831),
    50: (22.6955, 22.6828, 24.1732, 21.6879, 59.9148, 59.9197),
    60: (22.7362, 22.7208, 24.9599, 21.5242, 66.6225, 66.6322),
}
door_cell = (min(int(4.8 / HX), NX - 1), min(int(0.1 / HY), NY - 1),
             min(int(1.0 / HZ), NZ - 1))            # (24, 0, 5)

print()
print("=" * 78)
print("Verification vs C++ reference (room_extension.cpp output table)")
print("=" * 78)
print(f"{'t':>4} | {'mean-open':>10} {'mean-closed':>11} | "
      f"{'door-open':>10} {'door-closed':>11} | {'max-open':>9} {'max-closed':>10}")
worst = 0.0
for step in range(steps):
    t_pre = step * actual_dt
    advance(th_open, ROBIN_OPEN if t_pre >= DOOR_OPENS_AT else ROBIN_CLOSED, actual_dt)
    advance(th_closed, ROBIN_CLOSED, actual_dt)
    t = (step + 1) * actual_dt
    frames.append((t, th_open.copy(), th_closed.copy()))
    if int(round(t)) in REF:
        vals = (T_OUT + th_open.mean(), T_OUT + th_closed.mean(),
                T_OUT + th_open[door_cell], T_OUT + th_closed[door_cell],
                T_OUT + th_open.max(), T_OUT + th_closed.max())
        r = REF[int(round(t))]
        worst = max(worst, max(abs(v - rv) for v, rv in zip(vals, r)))
        print(f"{t:>4.0f} | {vals[0]:>10.4f} {vals[1]:>11.4f} | "
              f"{vals[2]:>10.4f} {vals[3]:>11.4f} | {vals[4]:>9.4f} {vals[5]:>10.4f}")
print(f"\nWorst absolute deviation from the C++ table: {worst:.2e} °C")
print()

# 4. Colour scale (fixed across the whole GIF) 
T_lo = min(T_OUT + th.min() for _, th_o, th_c in frames for th in (th_o, th_c))
room_temps = np.concatenate([ (T_OUT + th[~RACK_3D]).ravel()
                              for _, th_o, th_c in frames for th in (th_o, th_c) ])
VMIN = math.floor(T_lo) - 1.0
# top of the scale at the 99.9th percentile of NON-rack cells: the room dynamics
# (21-27 °C) spread over most of the colour map; rack cells saturate.
VMAX = float(np.clip(np.percentile(room_temps, 99.9), 27.0, 30.0))
norm = Normalize(vmin=VMIN, vmax=VMAX)
CMAP = plt.get_cmap("coolwarm")
print(f"Colour scale: {VMIN:.1f} .. {VMAX:.1f} °C "
      f"(hottest cells saturate; rack interiors reach {T_OUT + th_open.max():.1f} °C)")

# 5. Volumetric cube renderer (grid-cell quads) 
def voxel_collection(ax, T):
    """Draw one translucent quad per interface between a warmer and a colder
    cell (the warmer cell owns the face); opacity grows with temperature."""
    Ppad = np.full((NX + 2, NY + 2, NZ + 2), -1e30)
    Ppad[1:-1, 1:-1, 1:-1] = T
    D = (HX, HY, HZ)

    offs = {
        (1, 0, 0): ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)),
        (-1, 0, 0): ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
        (0, 1, 0): ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)),
        (0, -1, 0): ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
        (0, 0, 1): ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
        (0, 0, -1): ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
    }
    quads, temps = [], []
    for (dx, dy, dz), corners in offs.items():
        nbT = Ppad[1 + dx:NX + 1 + dx, 1 + dy:NY + 1 + dy, 1 + dz:NZ + 1 + dz]
        own = T > nbT
        ii, jj, kk = np.nonzero(own)
        if ii.size == 0:
            continue
        temps.append(T[own])
        face = np.empty((ii.size, 4, 3))
        for v, (ox, oy, oz) in enumerate(corners):
            face[:, v, 0] = (ii + ox) * D[0]
            face[:, v, 1] = (jj + oy) * D[1]
            face[:, v, 2] = (kk + oz) * D[2]
        quads.append(face)

    quads = np.concatenate(quads)
    temps = np.concatenate(temps)
    normv = norm(np.clip(temps, VMIN, VMAX))
    rgba = CMAP(normv)
    # cool cells nearly transparent, hot cells opaque -> hot spots glow through
    rgba[:, 3] = 0.06 + 0.94 * normv ** 2.2
    ax.add_collection3d(art3d.Poly3DCollection(
        quads, facecolors=rgba, edgecolors="none", shade=False))

def line3d(ax, segments, color, lw=1.6, ls="-"):
    """One Line3D from a list of vertex pairs, NaN-separated."""
    pts = []
    for (x0, y0, z0), (x1, y1, z1) in segments:
        pts += [(x0, y0, z0), (x1, y1, z1), (np.nan, np.nan, np.nan)]
    p = np.array(pts[:-1])
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color=color, lw=lw, ls=ls)

def box_segments(x0, x1, y0, y1, z0, z1):
    c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]
    return [(c[a], c[b]) for a, b in E]

def rect_segments(x0, x1, y, z0, z1):
    c = [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)]
    return [(c[0], c[1]), (c[1], c[2]), (c[2], c[3]), (c[3], c[0])]

SENSOR = (4.9, 0.1, 1.1)   # centre of cell (24, 0, 5) -- C++ sample (4.8, 0.1, 1.0)

def draw_scene(ax, T, door_is_open):
    ax.clear()
    voxel_collection(ax, T)
    for _name, _box, _p, _eta in RACKS:
        line3d(ax, box_segments(*_box), "#374151", lw=1.3, ls="--")
    line3d(ax, rect_segments(2.0, 3.6, LY, 1.2, 2.4), "#F59E0B", lw=2.0)
    line3d(ax, rect_segments(4.2, 5.4, 0.0, 0.0, 2.1),
           "#EF4444" if door_is_open else "#10B981", lw=2.2)
    ax.scatter([SENSOR[0]], [SENSOR[1]], [SENSOR[2]], marker="*", s=240,
               c="#33BBEE", edgecolors="black", linewidths=0.8,
               depthshade=False, zorder=10)
    ax.set_xlim(0, LX); ax.set_ylim(0, LY); ax.set_zlim(0, LZ)
    ax.set_box_aspect((LX, LY, LZ), zoom=1.06)
    ax.set_xlabel("x (m)", fontsize=9, labelpad=-8)
    ax.set_ylabel("y (m)", fontsize=9, labelpad=-8)
    ax.set_zlabel("z (m)", fontsize=9, labelpad=-8)
    ax.tick_params(labelsize=7, pad=-2)
    ax.view_init(elev=18, azim=-60)

# 6. Render the two-panel GIF
fig = plt.figure(figsize=(16.5, 7.0))
fig.subplots_adjust(left=0.01, right=0.90, bottom=0.06, top=0.78, wspace=0.02)
suptitle = fig.suptitle("", fontsize=16, fontweight="bold", y=0.97)
ax_open = fig.add_subplot(1, 2, 1, projection="3d")
ax_closed = fig.add_subplot(1, 2, 2, projection="3d")
cax = fig.add_axes([0.915, 0.20, 0.014, 0.52])
cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax)
cbar.set_label("Temperature T (°C)", fontsize=10)
cbar.outline.set_visible(False)
cbar.ax.tick_params(labelsize=8)
fig.text(0.01, 0.008,
         "Room 6 x 4 x 3 m as a solid cube of 30 x 20 x 15 grid cells; every interface between a warmer and a "
         "colder cell is drawn once as a translucent quad (opacity grows with temperature).\n"
         "Gray dashed boxes = equipment racks (750 W + 600 W). Orange outline = window (absorbed solar flux "
         "40 W/m$^2$). Door outline: green = closed, red = open (left panel opens it at t = 30 s).\n"
         "Colour scale saturates for the hottest cells (rack interiors reach ~67 °C). Cyan star = door "
         "sensor (4.8, 0.1, 1.0) m. AC: setpoint 22 °C, capacity 20 kW.",
         fontsize=9, color="#374151")

frame_images = []
for t, th_o, th_c in frames:
    draw_scene(ax_open, T_OUT + th_o, door_is_open=(t >= DOOR_OPENS_AT))
    draw_scene(ax_closed, T_OUT + th_c, door_is_open=False)
    ax_open.set_title("Door opens at t = 30 s\n"
                      f"mean {T_OUT + th_o.mean():.2f} °C, max {T_OUT + th_o.max():.1f} °C",
                      fontsize=11.5, pad=2)
    ax_closed.set_title("Door stays closed\n"
                        f"mean {T_OUT + th_c.mean():.2f} °C, max {T_OUT + th_c.max():.1f} °C",
                        fontsize=11.5, pad=2)
    _tb = dict(facecolor="white", alpha=0.8, edgecolor="none", pad=2.0)
    ax_open.text2D(0.02, 0.30, f"door sensor\n{T_OUT + th_o[door_cell]:.2f} °C",
                   transform=ax_open.transAxes, fontsize=10, color="#0F766E",
                   fontweight="bold", zorder=50, bbox=_tb)
    ax_closed.text2D(0.02, 0.30, f"door sensor\n{T_OUT + th_c[door_cell]:.2f} °C",
                     transform=ax_closed.transAxes, fontsize=10, color="#0F766E",
                     fontweight="bold", zorder=50, bbox=_tb)
    suptitle.set_text(f"Room extension model - 3D temperature evolution   t = {t:.0f} s")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    frame_images.append(Image.fromarray(buf[:, :, :3].copy()))

frame_images[0].save(GIF_PATH, save_all=True, append_images=frame_images[1:],
                     duration=130, loop=0, optimize=True)
print(f"Saved animation : {GIF_PATH.name}  ({GIF_PATH.stat().st_size / 1e6:.1f} MB, "
      f"{len(frame_images)} frames)")

picks = [0, 15, 30, 31, 45, 60]
w0, h0 = frame_images[0].size
contact = Image.new("RGB", (w0 * 2, h0 * 3), "white")
for pos, idx in enumerate(picks):
    contact.paste(frame_images[idx], ((pos % 2) * w0, (pos // 2) * h0))
plt.close(fig)
print("Done.")
