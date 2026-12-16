#include "CSRMatrix.h"
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <numbers>

constexpr double PI = std::numbers::pi;  

const int    N_GRID = 16;             
const double H = 1.0 / N_GRID;   
const double DT = H * H / 12.0;    
const double T_OBS  = 1.0 / 24.0;  

struct CaseData {
    std::string label;
    double xs, ys, zs;    
    double u_obs;         
    double q_star;    
};

const CaseData CASES[2] = {
    {"3D A", 0.37, 0.43, 0.61, 0.299423167500521, 0.040},
    {"3D B", 0.41, 0.57, 0.34, 0.235155871713616, 0.032},
};

inline int interior_index(int N, int i, int j, int k) {
    const int m = N - 1;
    return ((i - 1) * m + (j - 1)) * m + (k - 1);
}

CSRMatrix assemble_laplacian_3d(int N) {
    const int m = N - 1;
    const double inv_h2 = static_cast<double>(N) * static_cast<double>(N);
    CSRMatrix L(m * m * m, m * m * m);
    for (int i = 1; i <= m; ++i) {
        for (int j = 1; j <= m; ++j) {
            for (int k = 1; k <= m; ++k) {
                const int row = interior_index(N, i, j, k);
                if (i > 1) L.add(interior_index(N, i - 1, j, k), inv_h2);
                if (j > 1) L.add(interior_index(N, i, j - 1, k), inv_h2);
                if (k > 1) L.add(interior_index(N, i, j, k - 1), inv_h2);
                L.add(row, -6.0 * inv_h2);
                if (k < m) L.add(interior_index(N, i, j, k + 1), inv_h2);
                if (j < m) L.add(interior_index(N, i, j + 1, k), inv_h2);
                if (i < m) L.add(interior_index(N, i + 1, j, k), inv_h2);
                L.end_row(row);
            }
        }
    }
    return L;
}

std::vector<double> initial_field(int N) {
    const int m = N - 1;
    std::vector<double> U(m * m * m);
    for (int i = 1; i <= m; ++i)
        for (int j = 1; j <= m; ++j)
            for (int k = 1; k <= m; ++k)
                U[interior_index(N, i, j, k)] =
                    (std::sin(PI * i * H) + 0.3 * std::sin(2.0 * PI * i * H)) *
                    std::sin(PI * j * H) * std::sin(PI * k * H);
    return U;
}

double grid_value(const std::vector<double>& U, int N, int i, int j, int k) {
    if (i == 0 || i == N || j == 0 || j == N || k == 0 || k == N) return 0.0;
    return U[interior_index(N, i, j, k)];
}

void euler_step(const CSRMatrix& L, double alpha, double dt, std::vector<double>& U) {
    const std::vector<double> LU = L.matvec(U);
    const double c = alpha * dt;
    for (std::size_t a = 0; a < U.size(); ++a) U[a] += c * LU[a];
}

void advance_to(const CSRMatrix& L, double alpha, double t_end, std::vector<double>& U) {
    const long long n_full = static_cast<long long>(std::floor(t_end / DT));
    const double remaining = t_end - n_full * DT;
    for (long long s = 0; s < n_full; ++s) euler_step(L, alpha, DT, U);
    if (remaining > 1e-12) euler_step(L, alpha, remaining, U);
}

double trilinear(const std::vector<double>& U, int N, double xs, double ys, double zs) {
    int i = static_cast<int>(std::floor(xs / H));
    int j = static_cast<int>(std::floor(ys / H));
    int k = static_cast<int>(std::floor(zs / H));
    if (i < 0) i = 0;
    if (j < 0) j = 0;
    if (k < 0) k = 0;
    if (i > N - 1) i = N - 1;
    if (j > N - 1) j = N - 1;
    if (k > N - 1) k = N - 1;
    const double xi   = (xs - i * H) / H;  
    const double eta  = (ys - j * H) / H;
    const double zeta = (zs - k * H) / H;
    const double c000 = grid_value(U, N, i, j, k);
    const double c100 = grid_value(U, N, i + 1, j, k);
    const double c010 = grid_value(U, N, i, j + 1, k);
    const double c110 = grid_value(U, N, i + 1, j + 1, k);
    const double c001 = grid_value(U, N, i, j, k + 1);
    const double c101 = grid_value(U, N, i + 1, j, k + 1);
    const double c011 = grid_value(U, N, i, j + 1, k + 1);
    const double c111 = grid_value(U, N, i + 1, j + 1, k + 1);
    return (1.0 - zeta) * ((1.0 - eta) * ((1.0 - xi) * c000 + xi * c100) +
                           eta * ((1.0 - xi) * c010 + xi * c110)) +
           zeta * ((1.0 - eta) * ((1.0 - xi) * c001 + xi * c101) +
                   eta * ((1.0 - xi) * c011 + xi * c111));
}

double sensor_temperature(const CSRMatrix& L, int N, double alpha, const CaseData& c) {
    std::vector<double> U = initial_field(N);
    advance_to(L, alpha, T_OBS, U);
    return trilinear(U, N, c.xs, c.ys, c.zs);
}

double left_half_average(const std::vector<double>& U, int N) {
    double sum = 0.0;
    for (int i = 0; i <= N / 2; ++i) {                  
        const double wx = (i == 0 || i == N / 2) ? 0.5 : 1.0;
        for (int j = 0; j <= N; ++j) {
            const double wy = (j == 0 || j == N) ? 0.5 : 1.0;
            for (int k = 0; k <= N; ++k) {
                const double wz = (k == 0 || k == N) ? 0.5 : 1.0;
                sum += wx * wy * wz * grid_value(U, N, i, j, k);
            }
        }
    }
    return 2.0 * H * H * H * sum;
}

int main() {
    std::cout << std::setprecision(12);

    const CSRMatrix L = assemble_laplacian_3d(N_GRID);

    for (const CaseData& c : CASES) {
        std::cout << "=== case " << c.label << " ===\n";

        // 2(a) 
        double lo = 0.5, hi = 1.5;
        double R_lo = sensor_temperature(L, N_GRID, lo, c) - c.u_obs;
        double R_hi = sensor_temperature(L, N_GRID, hi, c) - c.u_obs;
        assert((R_lo > 0.0) != (R_hi > 0.0));

        double alpha_hat;
        if (R_lo == 0.0) {
            alpha_hat = lo;                       
        } else if (R_hi == 0.0) {
            alpha_hat = hi;                      
        } else {
            while (hi - lo > 1e-7) {              
                const double mid = 0.5 * (lo + hi);
                const double R_mid = sensor_temperature(L, N_GRID, mid, c) - c.u_obs;
                if (R_mid == 0.0) {             
                    lo = mid;
                    hi = mid;
                    break;
                }
                if ((R_mid > 0.0) == (R_lo > 0.0)) {
                    lo = mid;
                    R_lo = R_mid;
                } else {
                    hi = mid;
                }
            }
            alpha_hat = 0.5 * (lo + hi);         
        }
        const double S_hat = sensor_temperature(L, N_GRID, alpha_hat, c);
        std::cout << "2(a) alpha_hat = " << alpha_hat
                  << ", S(alpha_hat) = " << S_hat << "\n";

        // 2(b)
        std::vector<double> U = initial_field(N_GRID);
        double Q = left_half_average(U, N_GRID);  
        const double Q0 = Q;
        double t_prev = 0.0, Q_prev = Q;          
        double t_cross = 0.0, Q_cross = 0.0;      
        long long n_cross = 0;                    
        while (Q > c.q_star) {                    
            euler_step(L, alpha_hat, DT, U);
            ++n_cross;
            t_cross = n_cross * DT;               
            Q_cross = left_half_average(U, N_GRID);
            if (Q_cross <= c.q_star) break;      
            t_prev = t_cross;
            Q_prev = Q_cross;
        }
        std::cout << "2(b) Q(0) = " << Q0 << "\n";
        std::cout << "2(b) bracket: (t, Q) = (" << t_prev << ", " << Q_prev
                  << "), (" << t_cross << ", " << Q_cross << ")\n";

        // 2(c) 
        const double t_star =
            t_prev + (Q_prev - c.q_star) / (Q_prev - Q_cross) * (t_cross - t_prev);
        std::cout << "2(c) N = " << N_GRID << ", dt = " << DT
                  << ", t_hat_star = " << t_star << "\n";
    }
    return 0;
}

