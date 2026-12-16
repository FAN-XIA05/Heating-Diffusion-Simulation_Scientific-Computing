#include "CSRMatrix.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Illustrative room-scale anisotropic heat model.
// Temperatures are absolute degrees Celsius. The model includes conduction-like
// effective diffusion, equipment heat, solar flux, and Robin exchange. It does
// not solve airflow, buoyancy, or HVAC advection.
namespace {

constexpr double LX = 6.0;
constexpr double LY = 4.0;
constexpr double LZ = 3.0;
constexpr int NX = 30;
constexpr int NY = 20;
constexpr int NZ = 15;
constexpr double HX = LX / NX;
constexpr double HY = LY / NY;
constexpr double HZ = LZ / NZ;
constexpr int CELL_COUNT = NX * NY * NZ;

constexpr double RHO = 1.2;                 // kg/m^3
constexpr double CP = 1005.0;               // J/(kg K)
constexpr double RHO_CP = RHO * CP;
// Illustrative eddy/effective diffusivities (not molecular air properties).
// They approximate unresolved room mixing and are scenario parameters.
constexpr double ALPHA_X = 4.0e-4;          // effective m^2/s
constexpr double ALPHA_Y = 3.0e-4;
constexpr double ALPHA_Z = 5.0e-4;
constexpr double INITIAL_TEMP = 22.0;       // deg C
constexpr double OUTDOOR_TEMP = 35.0;       // deg C
constexpr double AC_SETPOINT = 22.0;        // deg C
constexpr double AC_CAPACITY = 20000.0;       // W, illustrative maximum cooling
constexpr double AC_GAIN = 3000.0;           // W/K thermostat response
constexpr double WALL_H = 1.0;              // W/(m^2 K), effective value
constexpr double WINDOW_H = 1.5;
constexpr double DOOR_CLOSED_H = 0.2;
constexpr double DOOR_OPEN_H = 15.0;        // simplified exchange condition
constexpr double SOLAR_FLUX = 80.0;         // W/m^2, illustrative incident flux
constexpr double SOLAR_ABSORPTIVITY = 0.50;
constexpr double DOOR_OPENS_AT = 30.0;      // seconds
constexpr double FINAL_TIME = 60.0;         // seconds
constexpr double SAFETY_FACTOR = 0.5;

struct Box {
    double x0, x1, y0, y1, z0, z1;
};

struct Equipment {
    std::string name;
    Box region;
    double electrical_power; 
    double heat_fraction;
};

const Equipment RACKS[] = {
    {"Rack 1", {1.2, 2.0, 1.0, 1.8, 0.2, 1.4}, 1500.0, 0.50},
    {"Rack 2", {3.6, 4.4, 2.2, 3.0, 0.2, 1.4}, 1200.0, 0.50},
};

enum class Face { XMin, XMax, YMin, YMax, ZMin, ZMax };

int cell_index(int i, int j, int k) {
    return (i * NY + j) * NZ + k;
}

bool in_box(double x, double y, double z, const Box& b) {
    return x >= b.x0 && x < b.x1 && y >= b.y0 && y < b.y1 &&
           z >= b.z0 && z < b.z1;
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

// Window patch on y = LY; door patch on y = 0.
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

double boundary_h(int i, int j, int k, Face f, double time) {
    if (f == Face::YMax && is_window(i, j, k)) return WINDOW_H;
    if (f == Face::YMin && is_door(i, j, k))
        return time < DOOR_OPENS_AT ? DOOR_CLOSED_H : DOOR_OPEN_H;
    return WALL_H;
}

// Effective first-order Robin loss rate for a cell-centred finite-volume cell.
// gamma = h_c/(rho*c_p) has units m/s. The half-cell conduction resistance and
// surface convection resistance are placed in series.
double robin_loss_rate(Face f, double h_conv) {
    const double d = face_spacing(f);
    const double alpha = face_alpha(f);
    const double gamma = h_conv / RHO_CP;
    return 1.0 / (d * (d / (2.0 * alpha) + 1.0 / gamma));
}

CSRMatrix assemble_operator(double door_open) {
    CSRMatrix A(CELL_COUNT, CELL_COUNT);
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                const int row = cell_index(i, j, k);
                double diagonal = 0.0;
                std::vector<std::pair<int, double>> neighbours;

                auto add_neighbor = [&](int ni, int nj, int nk, double weight) {
                    neighbours.emplace_back(cell_index(ni, nj, nk), weight);
                    diagonal -= weight;
                };
                if (i > 0) add_neighbor(i - 1, j, k, ALPHA_X / (HX * HX));
                if (j > 0) add_neighbor(i, j - 1, k, ALPHA_Y / (HY * HY));
                if (k > 0) add_neighbor(i, j, k - 1, ALPHA_Z / (HZ * HZ));
                if (k + 1 < NZ) add_neighbor(i, j, k + 1, ALPHA_Z / (HZ * HZ));
                if (j + 1 < NY) add_neighbor(i, j + 1, k, ALPHA_Y / (HY * HY));
                if (i + 1 < NX) add_neighbor(i + 1, j, k, ALPHA_X / (HX * HX));

                for (Face f : {Face::XMin, Face::XMax, Face::YMin,
                               Face::YMax, Face::ZMin, Face::ZMax}) {
                    if (on_face(i, j, k, f)) {
                        const double h_conv = boundary_h(i, j, k, f, door_open);
                        diagonal -= robin_loss_rate(f, h_conv);
                    }
                }

                neighbours.emplace_back(row, diagonal);
                std::sort(neighbours.begin(), neighbours.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [column, value] : neighbours) A.add(column, value);
                A.end_row(row);
            }
        }
    }
    return A;
}

std::vector<double> assemble_machine_source() {
    std::vector<double> source(CELL_COUNT, 0.0); // K/s from volumetric heating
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

        // Distribute total rack heat uniformly over the covered cell volume,
        // preserving the requested integrated heat release eta*P.
        const double volume = covered.size() * cell_volume;
        const double temperature_rate =
            rack.heat_fraction * rack.electrical_power / (RHO_CP * volume);
        for (int cell : covered) source[cell] += temperature_rate;
    }
    return source;
}

std::vector<double> assemble_boundary_source() {
    std::vector<double> source(CELL_COUNT, 0.0);
    for (int i = 0; i < NX; ++i) {
        for (int j = 0; j < NY; ++j) {
            for (int k = 0; k < NZ; ++k) {
                const int cell = cell_index(i, j, k);
                for (Face f : {Face::XMin, Face::XMax, Face::YMin,
                               Face::YMax, Face::ZMin, Face::ZMax}) {
                    if (!on_face(i, j, k, f)) continue;
                    // The Robin loss is already in the operator. This source
                    // contains only the solar Neumann flux contribution.
                    if (f == Face::YMax && is_window(i, j, k)) {
                        // Convert absorbed incident heat flux to a cell-average
                        // temperature rate: q'' A/(rho*c_p*cell volume).
                        source[cell] += SOLAR_ABSORPTIVITY * SOLAR_FLUX /
                                        (RHO_CP * HY);
                    }
                }
            }
        }
    }
    return source;
}

double stable_timestep(const CSRMatrix& A) {
    double max_decay_rate = 0.0;
    for (int row = 0; row < A.num_rows(); ++row)
        max_decay_rate = std::max(max_decay_rate, -A.get(row, row));
    if (!(max_decay_rate > 0.0)) throw std::runtime_error("invalid diffusion operator diagonal");
    return 1.0 / max_decay_rate;
}

void advance_explicit(const CSRMatrix& A,
                      const std::vector<double>& machine_source,
                      std::vector<double>& temperature,
                      double dt) {
    const std::vector<double> diffusion = A.matvec(temperature);
    const std::vector<double> boundary = assemble_boundary_source();
    double mean_absolute = OUTDOOR_TEMP;
    for (double theta : temperature) mean_absolute += theta / temperature.size();
    const double ac_power = std::clamp(AC_GAIN * (mean_absolute - AC_SETPOINT),
                                       0.0, AC_CAPACITY);
    const double ac_cooling_rate = ac_power / (RHO_CP * LX * LY * LZ);
    for (int cell = 0; cell < CELL_COUNT; ++cell)
        temperature[cell] += dt * (diffusion[cell] + machine_source[cell] + boundary[cell] -
                                   ac_cooling_rate);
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

} // namespace

int main() {
    try {
        const CSRMatrix closed_door_operator = assemble_operator(0.0);
        const CSRMatrix open_door_operator = assemble_operator(DOOR_OPENS_AT);
        const std::vector<double> equipment_source = assemble_machine_source();
        const double dt_max = std::min(stable_timestep(closed_door_operator),
                                       stable_timestep(open_door_operator));
        // One-second steps align the door event and output times with time levels.
        const double dt = std::min(1.0, SAFETY_FACTOR * dt_max);
        const int steps = static_cast<int>(std::ceil(FINAL_TIME / dt));
        const double actual_dt = FINAL_TIME / steps;

        // Solve for excess temperature theta = T - T_outdoor. Robin cooling
        // then contributes only a negative loss term; absolute values are
        // restored for reporting.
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

        double time = 0.0;
        for (int step = 0; step < steps; ++step) {
            const CSRMatrix& operator_open_case = time < DOOR_OPENS_AT
                                                      ? closed_door_operator
                                                      : open_door_operator;
            advance_explicit(operator_open_case, equipment_source, door_opens, actual_dt);
            advance_explicit(closed_door_operator, equipment_source,
                             door_stays_closed, actual_dt);
            time = (step + 1) * actual_dt;
            while (next_sample < sample_times.size() && time + 1.0e-10 >= sample_times[next_sample]) {
                print_sample(time);
                ++next_sample;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Room model error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
