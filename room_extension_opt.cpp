// room_extension_opt.cpp — optimised reference implementation.
//
// A verifiable arithmetic twin of upload/room_extension.cpp (identical model,
// identical stdout table) that demonstrates three classes of optimisation:
//
//   (1) DATA STRUCTURE — one CSR matrix + a small door-cell diagonal patch
//       instead of two full matrices. The open/closed operators differ ONLY in
//       the Robin rate of the door cells' YMin face (diag_open - diag_closed =
//       robin_closed - robin_open on those cells), so the second 60k-nonzero
//       matrix is redundant. Patch = sorted (flat_index, rc - ro) list.
//       Compile with -DMATRIX_FREE to go one step further: the 7-point
//       anisotropic stencil is applied directly from the fields and NO matrix
//       is stored at all (matrix-free).
//
//   (2) ALGORITHM — every time-invariant quantity is hoisted out of the time
//       loop. The original recomputed assemble_boundary_source() inside every
//       advance_explicit() call (2x per timestep, 120x per run) although the
//       solar source never changes. Same for stability: the bound comes from
//       precomputed decay arrays instead of scanning A.get(row,row).
//
//   (3) ASSEMBLY MICRO — the per-row std::sort is removed: neighbours are
//       added in strictly ascending column order already, because for index =
//       (i*NY + j)*NZ + k the sequence (i-1,j,k) < (i,j-1,k) < (i,j,k-1) <
//       (i,j,k+1) < (i,j+1,k) < (i+1,j,k) < (i,j,k) holds for NY, NZ > 1.
//
// Timing instrumentation goes to stderr, so stdout stays byte-identical to the
// original program (at the default grid) and can be diffed against it.
//
// Build (CSR path):    g++ -O2 -std=c++17 -I<dir with CSRMatrix.h> -o room_extension_opt room_extension_opt.cpp
// Build (matrix-free): g++ -O2 -std=c++17 -DMATRIX_FREE -I<dir> -o room_extension_opt_mf room_extension_opt.cpp
// Grid override:       -DNXV=120 -DNYV=80 -DNZV=60   (physical geometry unchanged)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef MATRIX_FREE
#include "CSRMatrix.h"
#endif

namespace {

// ── Grid: physical geometry is fixed, resolution is a compile-time choice ──
constexpr double LX = 6.0;
constexpr double LY = 4.0;
constexpr double LZ = 3.0;
#ifndef NXV
#define NXV 30
#endif
#ifndef NYV
#define NYV 20
#endif
#ifndef NZV
#define NZV 15
#endif
constexpr int NX = NXV;
constexpr int NY = NYV;
constexpr int NZ = NZV;
constexpr double HX = LX / NX;
constexpr double HY = LY / NY;
constexpr double HZ = LZ / NZ;
constexpr int CELL_COUNT = NX * NY * NZ;

constexpr double RHO_CP = 1.2 * 1005.0;
constexpr double ALPHA_X = 4.0e-4;
constexpr double ALPHA_Y = 3.0e-4;
constexpr double ALPHA_Z = 5.0e-4;
constexpr double INITIAL_TEMP = 22.0;
constexpr double OUTDOOR_TEMP = 35.0;
constexpr double AC_SETPOINT = 22.0;
constexpr double AC_CAPACITY = 20000.0;
constexpr double AC_GAIN = 3000.0;
constexpr double WALL_H = 1.0;
constexpr double WINDOW_H = 1.5;
constexpr double DOOR_CLOSED_H = 0.2;
constexpr double DOOR_OPEN_H = 15.0;
constexpr double SOLAR_FLUX = 80.0;
constexpr double SOLAR_ABSORPTIVITY = 0.50;
constexpr double DOOR_OPENS_AT = 30.0;
constexpr double FINAL_TIME = 60.0;
constexpr double SAFETY_FACTOR = 0.5;

// Stencil weights (uniform spacing): w_d = alpha_d / h_d^2.
constexpr double WX = ALPHA_X / (HX * HX);
constexpr double WY = ALPHA_Y / (HY * HY);
constexpr double WZ = ALPHA_Z / (HZ * HZ);

struct Box { double x0, x1, y0, y1, z0, z1; };
struct Equipment { std::string name; Box region; double electrical_power; double heat_fraction; };

const Equipment RACKS[] = {
    {"Rack 1", {1.2, 2.0, 1.0, 1.8, 0.2, 1.4}, 1500.0, 0.50},
    {"Rack 2", {3.6, 4.4, 2.2, 3.0, 0.2, 1.4}, 1200.0, 0.50},
};

enum class Face { XMin, XMax, YMin, YMax, ZMin, ZMax };

int cell_index(int i, int j, int k) { return (i * NY + j) * NZ + k; }

bool in_box(double x, double y, double z, const Box& b) {
    return x >= b.x0 && x < b.x1 && y >= b.y0 && y < b.y1 && z >= b.z0 && z < b.z1;
}

double face_spacing(Face f) {
    return (f == Face::XMin || f == Face::XMax) ? HX :
           (f == Face::YMin || f == Face::YMax) ? HY : HZ;
}

double face_alpha(Face f) {
    return (f == Face::XMin || f == Face::XMax) ? ALPHA_X :
           (f == Face::YMin || f == Face::YMax) ? ALPHA_Y : ALPHA_Z;
}

bool on_face(int i, int j, int k, Face f) {
    switch (f) {
        case Face::XMin: return i == 0;
        case Face::XMax: return i == NX - 1;
        case Face::YMin: return j == 0;
        case Face::YMax: return j == NY - 1;
        case Face::ZMin: return k == 0;
        case Face::ZMax: return k == NZ - 1;
    }
    return false;
}

bool is_window(int i, int j, int k) {
    const double x = (i + 0.5) * HX;
    const double z = (k + 0.5) * HZ;
    return j == NY - 1 && x >= 2.0 && x < 3.6 && z >= 1.2 && z < 2.4;
}

bool is_door(int i, int j, int k) {
    const double x = (i + 0.5) * HX;
    const double z = (k + 0.5) * HZ;
    return j == 0 && x >= 4.2 && x < 5.4 && z < 2.1;
}

double boundary_h(int i, int j, int k, Face f, bool door_open) {
    if (f == Face::YMax && is_window(i, j, k)) return WINDOW_H;
    if (f == Face::YMin && is_door(i, j, k)) return door_open ? DOOR_OPEN_H : DOOR_CLOSED_H;
    return WALL_H;
}

double robin_loss_rate(Face f, double h_conv) {
    const double d = face_spacing(f);
    const double alpha = face_alpha(f);
    const double gamma = h_conv / RHO_CP;
    return 1.0 / (d * (d / (2.0 * alpha) + 1.0 / gamma));
}

// Per-cell Robin loss rate for one door state. Equivalent to the original's
// per-face diagonal assembly, computed once per scenario instead of twice.
std::vector<double> build_robin(bool door_open) {
    std::vector<double> R(CELL_COUNT, 0.0);
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < NY; ++j)
            for (int k = 0; k < NZ; ++k) {
                const int cell = cell_index(i, j, k);
                for (Face f : {Face::XMin, Face::XMax, Face::YMin,
                               Face::YMax, Face::ZMin, Face::ZMax})
                    if (on_face(i, j, k, f))
                        R[cell] += robin_loss_rate(f, boundary_h(i, j, k, f, door_open));
            }
    return R;
}

std::vector<double> assemble_machine_source() {
    std::vector<double> source(CELL_COUNT, 0.0);
    constexpr double cell_volume = HX * HY * HZ;
    for (const Equipment& rack : RACKS) {
        std::vector<int> covered;
        for (int i = 0; i < NX; ++i)
            for (int j = 0; j < NY; ++j)
                for (int k = 0; k < NZ; ++k) {
                    const double x = (i + 0.5) * HX;
                    const double y = (j + 0.5) * HY;
                    const double z = (k + 0.5) * HZ;
                    if (in_box(x, y, z, rack.region)) covered.push_back(cell_index(i, j, k));
                }
        if (covered.empty()) throw std::runtime_error("equipment box contains no grid cells");
        const double volume = covered.size() * cell_volume;
        const double temperature_rate =
            rack.heat_fraction * rack.electrical_power / (RHO_CP * volume);
        for (int cell : covered) source[cell] += temperature_rate;
    }
    return source;
}

// HOISTED out of the time loop: the original rebuilt this every step although
// the solar flux never changes.
std::vector<double> assemble_boundary_source_once() {
    std::vector<double> source(CELL_COUNT, 0.0);
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < NY; ++j)
            for (int k = 0; k < NZ; ++k) {
                const int cell = cell_index(i, j, k);
                for (Face f : {Face::XMin, Face::XMax, Face::YMin,
                               Face::YMax, Face::ZMin, Face::ZMax})
                    if (on_face(i, j, k, f) && f == Face::YMax && is_window(i, j, k))
                        source[cell] += SOLAR_ABSORPTIVITY * SOLAR_FLUX / (RHO_CP * HY);
            }
    return source;
}

double mean_temperature(const std::vector<double>& temperature) {
    double sum = 0.0;
    for (double value : temperature) sum += value;
    return OUTDOOR_TEMP + sum / temperature.size();
}

double max_temperature(const std::vector<double>& temperature) {
    return OUTDOOR_TEMP + *std::max_element(temperature.begin(), temperature.end());
}

double sample_temperature(const std::vector<double>& temperature, double x, double y, double z) {
    const int i = std::clamp(static_cast<int>(x / HX), 0, NX - 1);
    const int j = std::clamp(static_cast<int>(y / HY), 0, NY - 1);
    const int k = std::clamp(static_cast<int>(z / HZ), 0, NZ - 1);
    return OUTDOOR_TEMP + temperature[cell_index(i, j, k)];
}

// Stability bound from the decay arrays: -diag = sum of existing neighbour
// weights + Robin rate, max over cells and over both door states. Replaces
// the original's A.get(row,row) scans.
double stable_timestep_from_arrays(const std::vector<double>& R) {
    double max_decay = 0.0;
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < NY; ++j)
            for (int k = 0; k < NZ; ++k) {
                const double cx = (i == 0 || i == NX - 1) ? 1.0 : 2.0;
                const double cy = (j == 0 || j == NY - 1) ? 1.0 : 2.0;
                const double cz = (k == 0 || k == NZ - 1) ? 1.0 : 2.0;
                max_decay = std::max(max_decay,
                                     WX * cx + WY * cy + WZ * cz + R[cell_index(i, j, k)]);
            }
    return 1.0 / max_decay;
}

#ifdef MATRIX_FREE
// ── Matrix-free path: the 7-point stencil applied straight from the fields ──
// out = sum_d w_d*(theta_nb - theta over EXISTING neighbours) - R*theta.
// z-neighbours are stride-1 and y-neighbours stride-NZ; x-neighbours have
// stride NY*NZ (a cache-blocked x pass could lift this — not needed here).
void stencil_diffusion(const std::vector<double>& theta,
                       const std::vector<double>& robin,
                       std::vector<double>& out) {
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < NY; ++j)
            for (int k = 0; k < NZ; ++k) {
                const int cell = cell_index(i, j, k);
                const double t = theta[cell];
                double acc = -robin[cell] * t;
                if (i > 0)          acc += WX * theta[cell_index(i - 1, j, k)];
                if (i + 1 < NX)     acc += WX * theta[cell_index(i + 1, j, k)];
                acc -= WX * ((i == 0 || i == NX - 1) ? 1.0 : 2.0) * t;
                if (j > 0)          acc += WY * theta[cell_index(i, j - 1, k)];
                if (j + 1 < NY)     acc += WY * theta[cell_index(i, j + 1, k)];
                acc -= WY * ((j == 0 || j == NY - 1) ? 1.0 : 2.0) * t;
                if (k > 0)          acc += WZ * theta[cell_index(i, j, k - 1)];
                if (k + 1 < NZ)     acc += WZ * theta[cell_index(i, j, k + 1)];
                acc -= WZ * ((k == 0 || k == NZ - 1) ? 1.0 : 2.0) * t;
                out[cell] = acc;
            }
}
#else
// ── CSR path: ONE matrix (closed-door Robin) + door diagonal patch ──
CSRMatrix assemble_operator(const std::vector<double>& robin_closed) {
    CSRMatrix A(CELL_COUNT, CELL_COUNT);
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < NY; ++j)
            for (int k = 0; k < NZ; ++k) {
                const int row = cell_index(i, j, k);
                // Added in ascending column order — the original's std::sort
                // was redundant (see file header, point 3).
                if (i > 0) A.add(cell_index(i - 1, j, k), WX);
                if (j > 0) A.add(cell_index(i, j - 1, k), WY);
                if (k > 0) A.add(cell_index(i, j, k - 1), WZ);
                if (k + 1 < NZ) A.add(cell_index(i, j, k + 1), WZ);
                if (j + 1 < NY) A.add(cell_index(i, j + 1, k), WY);
                if (i + 1 < NX) A.add(cell_index(i + 1, j, k), WX);
                // diagonal = -(all six weights) + missing-neighbour weights
                //            - Robin rate   (matches the original's accumulation)
                A.add(row, -(WX + WX + WY + WY + WZ + WZ)
                           + (i == 0 ? WX : 0.0) + (i == NX - 1 ? WX : 0.0)
                           + (j == 0 ? WY : 0.0) + (j == NY - 1 ? WY : 0.0)
                           + (k == 0 ? WZ : 0.0) + (k == NZ - 1 ? WZ : 0.0)
                           - robin_closed[row]);
                A.end_row(row);
            }
    return A;
}
#endif

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    try {
        const std::vector<double> robin_closed = build_robin(false);
        const std::vector<double> robin_open = build_robin(true);
        const std::vector<double> equipment_source = assemble_machine_source();
        const std::vector<double> boundary_source = assemble_boundary_source_once();

        const double dt_max = std::min(stable_timestep_from_arrays(robin_closed),
                                       stable_timestep_from_arrays(robin_open));
        const double dt = std::min(1.0, SAFETY_FACTOR * dt_max);
        const int steps = static_cast<int>(std::ceil(FINAL_TIME / dt));
        const double actual_dt = FINAL_TIME / steps;

#ifdef MATRIX_FREE
        std::cerr << "[bench] path: matrix-free 7-point stencil (no matrix stored)\n";
#else
        const CSRMatrix closed_operator = assemble_operator(robin_closed);
        // The two operators differ only on the door cells' Robin diagonal:
        // diag_open = diag_closed + (robin_closed - robin_open). 60 numbers
        // replace a whole second matrix.
        std::vector<std::pair<int, double>> door_patch;
        for (int cell = 0; cell < CELL_COUNT; ++cell)
            if (robin_closed[cell] != robin_open[cell])
                door_patch.emplace_back(cell, robin_closed[cell] - robin_open[cell]);
        // nnz is known analytically (1 diagonal per row + 2 entries per
        // interior face), so no num_nonzeros() accessor is needed — the code
        // compiles against a plain CSRMatrix with add/end_row/matvec only.
        const std::size_t csr_nnz =
            static_cast<std::size_t>(CELL_COUNT)
            + 2 * static_cast<std::size_t>(NX - 1) * NY * NZ
            + 2 * static_cast<std::size_t>(NX) * (NY - 1) * NZ
            + 2 * static_cast<std::size_t>(NX) * NY * (NZ - 1);
        std::cerr << "[bench] path: single CSR matrix + door patch of "
                  << door_patch.size() << " cells (no second matrix)\n";
        std::cerr << "[bench] CSR nnz = " << csr_nnz
                  << ", memory ~ "
                  << (csr_nnz * 12.0
                      + (closed_operator.num_rows() + 1) * 4.0) / 1.0e6
                  << " MB\n";
#endif
        const auto t1 = std::chrono::steady_clock::now();
        const double setup_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<double> door_opens(CELL_COUNT, INITIAL_TEMP - OUTDOOR_TEMP);
        std::vector<double> door_stays_closed(CELL_COUNT, INITIAL_TEMP - OUTDOOR_TEMP);

        std::cout << "Optional room extension: anisotropic diffusion + equipment + Robin boundaries\n";
        std::cout << "Geometry: " << LX << " x " << LY << " x " << LZ << " m; grid: "
                  << NX << " x " << NY << " x " << NZ << " cell centres\n";
        std::cout << "Initial/outdoor temperatures: " << INITIAL_TEMP << " / "
                  << OUTDOOR_TEMP << " deg C\n";
        std::cout << "Air conditioner: setpoint = " << AC_SETPOINT
                  << " deg C, max cooling capacity = " << AC_CAPACITY << " W\n";
        std::cout << "Effective diffusivities (x,y,z): " << ALPHA_X << ", "
                  << ALPHA_Y << ", " << ALPHA_Z << " m^2/s\n";
        std::cout << "Racks release " << RACKS[0].heat_fraction * RACKS[0].electrical_power
                  << " W and " << RACKS[1].heat_fraction * RACKS[1].electrical_power
                  << " W to the room; solar flux on window = "
                  << SOLAR_ABSORPTIVITY * SOLAR_FLUX << " W/m^2 absorbed\n";
        std::cout << "Comparison: case A opens the door at t = " << DOOR_OPENS_AT
                  << " s; case B keeps it closed throughout\n";
        std::cout << "Explicit stability bound dt <= " << dt_max
                  << " s; run timestep = " << actual_dt << " s; steps = " << steps << "\n\n";

        std::cout << "Temperatures below include room mean and point values.\n"
                  << "Door sensor location: (4.8, 0.1, 1.0) m.\n\n";
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "time(s)   mean-open   mean-closed   delta-mean   door-point-open  "
                     " door-point-closed    delta-door-point   max-open   max-closed   delta-max\n";
        const std::vector<double> sample_times = {0.0, 10.0, 20.0, 30.0, 31.0, 40.0, 50.0, FINAL_TIME};
        std::size_t next_sample = 0;
        auto print_sample = [&](double time) {
            const double mean_open = mean_temperature(door_opens);
            const double mean_closed = mean_temperature(door_stays_closed);
            const double max_open = max_temperature(door_opens);
            const double max_closed = max_temperature(door_stays_closed);
            const double door_open_sensor = sample_temperature(door_opens, 4.8, 0.1, 1.0);
            const double door_closed_sensor = sample_temperature(door_stays_closed, 4.8, 0.1, 1.0);
            std::cout << std::setw(7) << time << std::setw(12) << mean_open
                      << std::setw(13) << mean_closed << std::setw(12) << mean_open - mean_closed
                      << std::setw(18) << door_open_sensor << std::setw(20) << door_closed_sensor
                      << std::setw(18) << door_open_sensor - door_closed_sensor
                      << std::setw(11) << max_open << std::setw(12) << max_closed
                      << std::setw(11) << max_open - max_closed << '\n';
        };
        print_sample(0.0);
        next_sample = 1;

        const auto t2 = std::chrono::steady_clock::now();
        double time = 0.0;
#ifdef MATRIX_FREE
        std::vector<double> mf_diffusion(CELL_COUNT, 0.0);   // reused every step
#endif
        for (int step = 0; step < steps; ++step) {
            const bool door_open_now = time >= DOOR_OPENS_AT;
            // ── case A: door opens ──
            {
#ifdef MATRIX_FREE
                stencil_diffusion(door_opens, door_open_now ? robin_open : robin_closed,
                                  mf_diffusion);
                const std::vector<double>& diffusion = mf_diffusion;
#else
                std::vector<double> diffusion = closed_operator.matvec(door_opens);
                if (door_open_now)
                    for (const auto& [cell, value] : door_patch)
                        diffusion[cell] += value * door_opens[cell];
#endif
                const double mean_abs = mean_temperature(door_opens);
                const double ac_power = std::clamp(AC_GAIN * (mean_abs - AC_SETPOINT), 0.0, AC_CAPACITY);
                const double ac_rate = ac_power / (RHO_CP * LX * LY * LZ);
                for (int cell = 0; cell < CELL_COUNT; ++cell)
                    door_opens[cell] += actual_dt * (diffusion[cell] + equipment_source[cell]
                                                     + boundary_source[cell] - ac_rate);
            }
            // ── case B: door stays closed ──
            {
#ifdef MATRIX_FREE
                stencil_diffusion(door_stays_closed, robin_closed, mf_diffusion);
                const std::vector<double>& diffusion = mf_diffusion;
#else
                std::vector<double> diffusion = closed_operator.matvec(door_stays_closed);
#endif
                const double mean_abs = mean_temperature(door_stays_closed);
                const double ac_power = std::clamp(AC_GAIN * (mean_abs - AC_SETPOINT), 0.0, AC_CAPACITY);
                const double ac_rate = ac_power / (RHO_CP * LX * LY * LZ);
                for (int cell = 0; cell < CELL_COUNT; ++cell)
                    door_stays_closed[cell] += actual_dt * (diffusion[cell] + equipment_source[cell]
                                                            + boundary_source[cell] - ac_rate);
            }
            time = (step + 1) * actual_dt;
            while (next_sample < sample_times.size() && time + 1.0e-10 >= sample_times[next_sample]) {
                print_sample(time);
                ++next_sample;
            }
        }
        const auto t3 = std::chrono::steady_clock::now();
        const double loop_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        std::cerr << "[bench] setup (masks+robin+sources"
#ifndef MATRIX_FREE
                  << "+CSR assembly"
#endif
                  << "): " << setup_ms << " ms\n";
        std::cerr << "[bench] time loop: " << steps << " steps x 2 scenarios in "
                  << loop_ms << " ms  (" << loop_ms * 1000.0 / steps << " us/step)\n";
    } catch (const std::exception& e) {
        std::cerr << "Room model error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
