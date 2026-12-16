#include "CSRMatrix.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr double PI = std::numbers::pi;
constexpr int N_GRID = 16;
constexpr double H = 1.0 / N_GRID;
constexpr double DT = H * H / 12.0;
constexpr double T_OBS = 1.0 / 24.0;
constexpr double ALPHA_LO = 0.5;
constexpr double ALPHA_HI = 1.5;
constexpr double ROOT_TOL = 1.0e-7;
constexpr double CG_REL_TOL = 1.0e-12;
constexpr int CG_MAX_ITERS = 200;

struct CaseData {
    std::string label;
    double xs;
    double ys;
    double zs;
    double observed;
    double threshold;
};

constexpr CaseData CASES[] = {
    {"3D A", 0.37, 0.43, 0.61, 0.299423167500521, 0.040},
    {"3D B", 0.41, 0.57, 0.34, 0.235155871713616, 0.032},
};

struct SolverStats {
    long long solves = 0;
    long long iterations = 0;
    int max_iterations = 0;
    double max_relative_residual = 0.0;

    void record(int iters, double relative_residual) {
        ++solves;
        iterations += iters;
        max_iterations = std::max(max_iterations, iters);
        max_relative_residual = std::max(max_relative_residual, relative_residual);
    }
};

struct Result {
    double alpha_hat = 0.0;
    double sensor_at_fit = 0.0;
    double q0 = 0.0;
    double t_previous = 0.0;
    double q_previous = 0.0;
    double t_crossing = 0.0;
    double q_crossing = 0.0;
    double t_hat = 0.0;
};

inline int interior_index(int i, int j, int k) {
    constexpr int m = N_GRID - 1;
    return ((i - 1) * m + (j - 1)) * m + (k - 1);
}

CSRMatrix assemble_laplacian_3d() {
    constexpr int m = N_GRID - 1;
    constexpr int count = m * m * m;
    constexpr double inv_h2 = 1.0 / (H * H);

    CSRMatrix L(count, count);
    for (int i = 1; i <= m; ++i) {
        for (int j = 1; j <= m; ++j) {
            for (int k = 1; k <= m; ++k) {
                const int row = interior_index(i, j, k);

                // Keep column indices increasing in each CSR row.
                if (i > 1) L.add(interior_index(i - 1, j, k), inv_h2);
                if (j > 1) L.add(interior_index(i, j - 1, k), inv_h2);
                if (k > 1) L.add(interior_index(i, j, k - 1), inv_h2);
                L.add(row, -6.0 * inv_h2);
                if (k < m) L.add(interior_index(i, j, k + 1), inv_h2);
                if (j < m) L.add(interior_index(i, j + 1, k), inv_h2);
                if (i < m) L.add(interior_index(i + 1, j, k), inv_h2);
                L.end_row(row);
            }
        }
    }
    return L;
}

CSRMatrix assemble_backward_euler_matrix(const CSRMatrix& L,
                                         double alpha,
                                         double dt) {
    const int n = L.num_rows();
    CSRMatrix identity(n, n);
    for (int row = 0; row < n; ++row) {
        identity.add(row, 1.0);
        identity.end_row(row);
    }
    // L rows are sorted, so the CSR merge addition is valid.
    return identity + (L * (-alpha * dt));
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) throw std::runtime_error("dot: vector size mismatch");
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}

int conjugate_gradient(const CSRMatrix& A,
                       const std::vector<double>& rhs,
                       std::vector<double>& x,
                       SolverStats& stats) {
    const double rhs_norm = std::sqrt(dot(rhs, rhs));
    if (rhs_norm == 0.0) {
        std::fill(x.begin(), x.end(), 0.0);
        stats.record(0, 0.0);
        return 0;
    }

    std::vector<double> Ax = A.matvec(x);
    std::vector<double> r(rhs.size()), p(rhs.size());
    for (std::size_t i = 0; i < rhs.size(); ++i) {
        r[i] = rhs[i] - Ax[i];
        p[i] = r[i];
    }

    double rr = dot(r, r);
    double relative_residual = std::sqrt(rr) / rhs_norm;
    if (relative_residual <= CG_REL_TOL) {
        stats.record(0, relative_residual);
        return 0;
    }

    for (int iteration = 1; iteration <= CG_MAX_ITERS; ++iteration) {
        const std::vector<double> Ap = A.matvec(p);
        const double pAp = dot(p, Ap);
        if (!(pAp > 0.0) || !std::isfinite(pAp))
            throw std::runtime_error("CG breakdown: matrix is not numerically positive definite");

        const double step = rr / pAp;
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += step * p[i];
            r[i] -= step * Ap[i];
        }

        const double rr_new = dot(r, r);
        relative_residual = std::sqrt(rr_new) / rhs_norm;
        if (relative_residual <= CG_REL_TOL) {
            stats.record(iteration, relative_residual);
            return iteration;
        }

        const double beta = rr_new / rr;
        for (std::size_t i = 0; i < p.size(); ++i) p[i] = r[i] + beta * p[i];
        rr = rr_new;
    }

    throw std::runtime_error("CG failed to converge within CG_MAX_ITERS");
}

std::vector<double> initial_field() {
    constexpr int m = N_GRID - 1;
    std::vector<double> U(m * m * m);
    for (int i = 1; i <= m; ++i)
        for (int j = 1; j <= m; ++j)
            for (int k = 1; k <= m; ++k) {
                const double x = i * H;
                const double y = j * H;
                const double z = k * H;
                U[interior_index(i, j, k)] =
                    (std::sin(PI * x) + 0.3 * std::sin(2.0 * PI * x)) *
                    std::sin(PI * y) * std::sin(PI * z);
            }
    return U;
}

void forward_euler_step(const CSRMatrix& L,
                        double alpha,
                        double dt,
                        std::vector<double>& U) {
    const std::vector<double> LU = L.matvec(U);
    for (std::size_t i = 0; i < U.size(); ++i) U[i] += alpha * dt * LU[i];
}

void backward_euler_step(const CSRMatrix& A,
                         std::vector<double>& U,
                         SolverStats& stats) {
    const std::vector<double> rhs = U;
    // U^n is a good initial guess for U^(n+1), and reduces CG work.
    conjugate_gradient(A, rhs, U, stats);
}

void advance_to(const CSRMatrix& L,
                double alpha,
                double t_end,
                std::vector<double>& U,
                bool backward,
                SolverStats& stats) {
    const long long full_steps = static_cast<long long>(std::floor(t_end / DT));
    const double remaining = t_end - full_steps * DT;
    const CSRMatrix A = backward ? assemble_backward_euler_matrix(L, alpha, DT)
                                 : CSRMatrix(0, 0);

    for (long long n = 0; n < full_steps; ++n) {
        if (backward) backward_euler_step(A, U, stats);
        else forward_euler_step(L, alpha, DT, U);
    }

    if (remaining > 1.0e-12) {
        if (backward) {
            const CSRMatrix A_partial = assemble_backward_euler_matrix(L, alpha, remaining);
            backward_euler_step(A_partial, U, stats);
        } else {
            forward_euler_step(L, alpha, remaining, U);
        }
    }
}

double grid_value(const std::vector<double>& U, int i, int j, int k) {
    if (i == 0 || i == N_GRID || j == 0 || j == N_GRID || k == 0 || k == N_GRID)
        return 0.0;
    return U[interior_index(i, j, k)];
}

double trilinear(const std::vector<double>& U, const CaseData& c) {
    int i = static_cast<int>(std::floor(c.xs / H));
    int j = static_cast<int>(std::floor(c.ys / H));
    int k = static_cast<int>(std::floor(c.zs / H));
    i = std::clamp(i, 0, N_GRID - 1);
    j = std::clamp(j, 0, N_GRID - 1);
    k = std::clamp(k, 0, N_GRID - 1);

    const double xi = (c.xs - i * H) / H;
    const double eta = (c.ys - j * H) / H;
    const double zeta = (c.zs - k * H) / H;
    const double c000 = grid_value(U, i, j, k);
    const double c100 = grid_value(U, i + 1, j, k);
    const double c010 = grid_value(U, i, j + 1, k);
    const double c110 = grid_value(U, i + 1, j + 1, k);
    const double c001 = grid_value(U, i, j, k + 1);
    const double c101 = grid_value(U, i + 1, j, k + 1);
    const double c011 = grid_value(U, i, j + 1, k + 1);
    const double c111 = grid_value(U, i + 1, j + 1, k + 1);

    return (1.0 - zeta) *
               ((1.0 - eta) * ((1.0 - xi) * c000 + xi * c100) +
                eta * ((1.0 - xi) * c010 + xi * c110)) +
           zeta * ((1.0 - eta) * ((1.0 - xi) * c001 + xi * c101) +
                   eta * ((1.0 - xi) * c011 + xi * c111));
}

double sensor_temperature(const CSRMatrix& L,
                          const CaseData& c,
                          double alpha,
                          bool backward,
                          SolverStats& stats) {
    std::vector<double> U = initial_field();
    advance_to(L, alpha, T_OBS, U, backward, stats);
    return trilinear(U, c);
}

double left_half_average(const std::vector<double>& U) {
    double sum = 0.0;
    for (int i = 0; i <= N_GRID / 2; ++i) {
        const double wx = (i == 0 || i == N_GRID / 2) ? 0.5 : 1.0;
        for (int j = 0; j <= N_GRID; ++j) {
            const double wy = (j == 0 || j == N_GRID) ? 0.5 : 1.0;
            for (int k = 0; k <= N_GRID; ++k) {
                const double wz = (k == 0 || k == N_GRID) ? 0.5 : 1.0;
                sum += wx * wy * wz * grid_value(U, i, j, k);
            }
        }
    }
    // The left-half volume is 1/2, so divide its integral by that volume.
    return 2.0 * H * H * H * sum;
}

double fitted_sensor(const CSRMatrix& L,
                     const CaseData& c,
                     double alpha,
                     bool backward,
                     SolverStats& stats) {
    return sensor_temperature(L, c, alpha, backward, stats);
}

Result run_case(const CSRMatrix& L,
                const CaseData& c,
                bool backward,
                SolverStats& stats) {
    double lo = ALPHA_LO;
    double hi = ALPHA_HI;
    double r_lo = fitted_sensor(L, c, lo, backward, stats) - c.observed;
    double r_hi = fitted_sensor(L, c, hi, backward, stats) - c.observed;

    if (r_lo == 0.0) hi = lo;
    else if (r_hi == 0.0) lo = hi;
    else if ((r_lo > 0.0) == (r_hi > 0.0))
        throw std::runtime_error("diffusivity residual is not bracketed on [0.5, 1.5]");

    while (hi - lo > ROOT_TOL) {
        const double mid = 0.5 * (lo + hi);
        const double r_mid = fitted_sensor(L, c, mid, backward, stats) - c.observed;
        if (r_mid == 0.0) {
            lo = hi = mid;
            break;
        }
        if ((r_mid > 0.0) == (r_lo > 0.0)) {
            lo = mid;
            r_lo = r_mid;
        } else {
            hi = mid;
            r_hi = r_mid;
        }
    }

    Result result;
    result.alpha_hat = 0.5 * (lo + hi);
    result.sensor_at_fit = fitted_sensor(L, c, result.alpha_hat, backward, stats);

    std::vector<double> U = initial_field();
    double q = left_half_average(U);
    result.q0 = q;
    if (q <= c.threshold)
        throw std::runtime_error("initial left-half average is already below the threshold");

    double t_prev = 0.0;
    double q_prev = q;
    long long step_index = 0;
    const CSRMatrix A = backward
                            ? assemble_backward_euler_matrix(L, result.alpha_hat, DT)
                            : CSRMatrix(0, 0);

    while (q > c.threshold) {
        if (backward)
            backward_euler_step(A, U, stats);
        else
            forward_euler_step(L, result.alpha_hat, DT, U);

        ++step_index;
        q = left_half_average(U);
        const double t = step_index * DT;
        if (q <= c.threshold) {
            result.t_previous = t_prev;
            result.q_previous = q_prev;
            result.t_crossing = t;
            result.q_crossing = q;
            break;
        }
        t_prev = t;
        q_prev = q;

        if (step_index > 1000000)
            throw std::runtime_error("threshold was not reached within one million steps");
    }

    const double denom = result.q_previous - result.q_crossing;
    if (denom == 0.0) {
        result.t_hat = result.t_crossing;
        return result;
    }
    
    result.t_hat = result.t_previous +
                   (result.q_previous - c.threshold) /
                       (result.q_previous - result.q_crossing) *
                       (result.t_crossing - result.t_previous);
    return result;
}
}

int main() {
    try {
        std::cout << std::setprecision(12);
        const CSRMatrix L = assemble_laplacian_3d();

        std::cout << "Part III: Forward Euler baseline vs Backward Euler replacement\n";
        std::cout << "N = " << N_GRID << ", h = " << H << ", dt = " << DT
                  << ", T_obs = " << T_OBS << "\n";
        std::cout << "CG relative tolerance = " << CG_REL_TOL
                  << ", maximum iterations = " << CG_MAX_ITERS << "\n\n";

        std::cout << "Case" << std::string(10, ' ') << "Method" << std::string(5, ' ') << "N" << std::string(13, ' ') << "dt" << std::string(12, ' ') << "alpha_hat" << std::string(3, ' ')<< "sensor(alpha_hat)" << std::string(3, ' ') << "Q(0)" << std::string(10, ' ')<< "t_hat_star\n";

        for (const CaseData& c : CASES) {
            SolverStats no_solver_stats;
            const Result forward = run_case(L, c, false, no_solver_stats);
            std::cout << c.label << "\tForward Euler\t" << N_GRID << "\t" << DT << "\t"
                      << forward.alpha_hat << "\t" << forward.sensor_at_fit << "\t"
                      << forward.q0 << "\t" << forward.t_hat << "\n";
            std::cout << "  Forward Euler threshold: q* = " << c.threshold
                      << ", Q(0) = " << forward.q0 << "; bracket (t_prev, Q_prev) = ("
                      << forward.t_previous << ", " << forward.q_previous
                      << "), (t_cross, Q_cross) = (" << forward.t_crossing << ", "
                      << forward.q_crossing << "); t_hat* = " << forward.t_hat << "\n";

            SolverStats backward_stats;
            const Result backward = run_case(L, c, true, backward_stats);
            std::cout << c.label << "\tBackward Euler\t" << N_GRID << "\t" << DT << "\t"
                      << backward.alpha_hat << "\t" << backward.sensor_at_fit << "\t"
                      << backward.q0 << "\t" << backward.t_hat << "\n";

            std::cout << "  Backward Euler CG: " << backward_stats.solves
                      << " solves, " << backward_stats.iterations << " total iterations, "
                      << backward_stats.max_iterations << " max iterations/solve, max relative residual = "
                      << backward_stats.max_relative_residual << "\n";
            std::cout << "  Backward Euler threshold: q* = " << c.threshold
                      << ", Q(0) = " << backward.q0 << "; bracket (t_prev, Q_prev) = ("
                      << backward.t_previous << ", " << backward.q_previous
                      << "), (t_cross, Q_cross) = (" << backward.t_crossing << ", "
                      << backward.q_crossing << "); t_hat* = " << backward.t_hat << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
